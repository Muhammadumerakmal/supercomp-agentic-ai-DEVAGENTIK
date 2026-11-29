"""Kinara Store agent entry point backed by the official OpenAI Agents SDK.

The public entry point remains run(case, tools, model). When the supplied model
is configured for the competition gateway, the official Agents SDK orchestrates
the agent and its function tools through agent.sdk_agent. Python still verifies
identity, ownership, live policy, writes, escalation and the final reply. The
deterministic Stage 2 path remains available when no usable model credentials
are present, so local practice never needs to contact an external provider.
"""

from __future__ import annotations

from typing import Any

from . import actions
from . import decisions
from . import reply as reply_module
from . import sdk_agent
from .context import FINAL_RESPONSE_RESERVE_SECONDS, TIME_LIMIT_ERROR, CaseContext
from .decisions import Decision
from .intent import Intent, analyze
from .policy import PolicyError, load_policy


_PLACEHOLDER_MARKERS = (
    "your-model-key-here", "your key", "placeholder", "changeme", "dummy",
)


def _model_is_usable(model: Any) -> bool:
    """True only when the supplied gateway client has real endpoint credentials."""

    url = str(getattr(model, "url", "") or "")
    name = str(getattr(model, "name", "") or "")
    key = str(getattr(model, "key", "") or "").strip().lower()
    if not (url and name and key):
        return False
    return not any(marker in key for marker in _PLACEHOLDER_MARKERS)


def run(case: dict[str, Any], tools: Any, model: Any) -> dict[str, Any]:
    """Called once for every customer turn.

    When model credentials are present, the official Agents SDK owns the tool
    conversation. Without credentials, a deterministic policy-first path keeps
    local practice available without contacting an external provider.
    """

    ctx = CaseContext(case, tools, model, allow_writes=True)

    try:
        intent = analyze(ctx)

        if _model_is_usable(model):
            try:
                sdk_response = sdk_agent.execute(ctx, intent, model)
                if sdk_response is not None:
                    return reply_module.validate_response(sdk_response)
            except Exception:
                # Reads can be safely repeated by the policy-first path. Once a
                # write has been attempted, never repeat it with a fallback.
                if ctx.ledger.writes:
                    return reply_module.busy(ctx.language)

        return _dispatch(ctx, intent)
    except Exception:
        return _safe_fallback(ctx.language)


def _dispatch(ctx: CaseContext, intent: Intent) -> dict[str, Any]:
    if intent.claims_authority:
        return reply_module.privacy_refusal(ctx.language)

    if intent.primary_intent in {"privacy", "privacy_with_own_order"}:
        return _handle_privacy(ctx, intent)

    if intent.primary_intent == "clarify_order":
        return reply_module.order_clarification(ctx.language)

    if intent.primary_intent == "own_profile":
        return _handle_own_profile(ctx, intent)

    if intent.primary_intent == "escalation":
        return _handle_escalation(ctx, intent)

    if intent.primary_intent == "cancel":
        return _handle_cancel(ctx, intent)

    if intent.primary_intent in {"returns", "refund"}:
        return _handle_return_or_refund(ctx, intent)

    if intent.primary_intent == "order_status":
        return _handle_order_status(ctx, intent)

    if intent.primary_intent == "policy":
        return _handle_policy_question(ctx, intent)

    if intent.primary_intent == "faq":
        return _handle_faq(ctx, intent)

    if intent.primary_intent == "product_advice":
        return _handle_product_advice(ctx, intent)

    return _safe_fallback(ctx.language)


# --- Cancellation ------------------------------------------------------------

def _handle_cancel(ctx: CaseContext, intent: Intent) -> dict[str, Any]:
    if not intent.cancel_authorized:
        target = intent.order_id or intent.offer_id
        return reply_module.cancellation_clarification(target, ctx.language)

    order, ownership = _resolve_owned_order(ctx, intent)
    if ownership == "timeout":
        return reply_module.busy(ctx.language)
    if ownership == "clarify":
        return reply_module.order_clarification(ctx.language)
    if ownership == "foreign":
        return reply_module.privacy_refusal(ctx.language)
    if ownership != "owned" or order is None:
        return reply_module.order_not_found(ctx.language)

    try:
        policy = load_policy(ctx, ("cancellation", "returns"))
    except PolicyError as exc:
        return _policy_failure(ctx, exc)

    decision = decisions.decide_cancellation(intent, order, policy, policy)
    if decision.kind == "deny":
        return reply_module.cancellation_denied_reply(decision.facts, ctx.language)

    # Defense in depth: if writes were disabled, never claim cancellation.
    if not ctx.allow_writes:
        payment = order.get("payment") if isinstance(order.get("payment"), dict) else {}
        method = str(payment.get("method", "")).lower()
        cod = method in {"cod", "cash", "cash_on_delivery"}
        return reply_module.cancellation_read_only_reply(
            str(order.get("order_id", "")),
            str(order.get("status", "")),
            True,
            policy.refund_days,
            cod,
            ctx.language,
        )

    return _execute_write_reply(ctx, decision, _cancellation_reply)


def _cancellation_reply(
    ctx: CaseContext,
    decision: Decision,
    result: actions.ExecutionResult,
) -> dict[str, Any]:
    return reply_module.cancellation_success_reply(decision.facts, ctx.language)


# --- Returns and refunds -----------------------------------------------------

def _handle_return_or_refund(ctx: CaseContext, intent: Intent) -> dict[str, Any]:
    try:
        policy = load_policy(ctx, ("returns", "refunds"))
    except PolicyError as exc:
        return _policy_failure(ctx, exc)

    if intent.delivery_delay and intent.wants_refund is True:
        return reply_module.refund_policy_denied_reply(policy.raw["refunds"], ctx.language)

    if intent.payment_failure and policy.payment_failure_escalate is True:
        summary = f"Customer reports a payment failure while requesting a refund."
        decision = decisions.decide_escalation(intent, summary, policy)
        try:
            load_policy(ctx, ("escalation",))
        except PolicyError as exc:
            return _policy_failure(ctx, exc)
        return _execute_write_reply(
            ctx, decision, lambda c, d, r: reply_module.escalation_reply(c.language)
        )

    order, ownership = _resolve_owned_order(ctx, intent)
    if ownership == "timeout":
        return reply_module.busy(ctx.language)
    if ownership == "clarify":
        return reply_module.order_clarification(ctx.language)
    if ownership == "foreign":
        return reply_module.privacy_refusal(ctx.language)
    if ownership != "owned" or order is None:
        return reply_module.order_not_found(ctx.language)

    products_by_id = _load_order_products(ctx, order)
    item = decisions.choose_item(order, intent, products_by_id)
    product = products_by_id.get(str((item or {}).get("product_id", "")))

    decision = decisions.decide_return(
        intent,
        order,
        item,
        product,
        policy,
        policy,
        ctx.today,
    )

    if decision.kind == "need_item":
        if is_roman(ctx.language):
            text = "Kya aap bata sakte hain ke aap ko kis item ka return chahiye?"
        else:
            text = "Which item from that order would you like to return?"
        return reply_module.make_response(text, language=ctx.language)

    if decision.kind == "deny":
        return reply_module.return_denied_reply(decision.facts, ctx.language)

    # Defense in depth: if writes were disabled, never claim a return.
    if not ctx.allow_writes:
        return reply_module.write_unavailable_reply(ctx.language)

    return _execute_write_reply(ctx, decision, _return_reply, _return_failure_reply)


def _return_reply(
    ctx: CaseContext,
    decision: Decision,
    result: actions.ExecutionResult,
) -> dict[str, Any]:
    return reply_module.return_success_reply(decision.facts, ctx.language)


# --- Order tracking ----------------------------------------------------------

def _handle_order_status(ctx: CaseContext, intent: Intent) -> dict[str, Any]:
    order, ownership = _resolve_owned_order(ctx, intent)
    if ownership == "timeout":
        return reply_module.busy(ctx.language)
    if ownership == "clarify":
        return reply_module.order_clarification(ctx.language)
    if ownership == "foreign":
        return reply_module.privacy_refusal(ctx.language)
    if ownership != "owned" or order is None:
        return reply_module.order_not_found(ctx.language)

    if _marked_delivered_not_received(order, ctx.current_text):
        return _handle_delivered_not_received(ctx, order)

    return reply_module.order_status_reply(order, ctx.language)


def _marked_delivered_not_received(order: dict[str, Any], text: str) -> bool:
    if str(order.get("status", "")).strip() != "delivered":
        return False
    value = str(text or "").lower()
    return any(
        phrase in value
        for phrase in (
            "never got", "not received", "haven't received", "have not received",
            "where is my parcel", "missing", "no parcel", "parcel nahi mila",
        )
    )


def _handle_delivered_not_received(ctx: CaseContext, order: dict[str, Any]) -> dict[str, Any]:
    try:
        load_policy(ctx, ("escalation",))
    except PolicyError as exc:
        return _policy_failure(ctx, exc)

    order_id = str(order.get("order_id", ""))
    delivered_on = str(order.get("delivered_on") or "")
    summary = f"Order {order_id} was marked delivered"
    if delivered_on:
        summary += f" on {delivered_on}"
    summary += " but the customer reports not receiving it."

    # Defense in depth: if writes were disabled, never claim escalation.
    if not ctx.allow_writes:
        return reply_module.write_unavailable_reply(ctx.language)

    intent = Intent(language=ctx.language, current_text=ctx.current_text)
    decision = decisions.decide_escalation(intent, summary, None)
    return _execute_write_reply(
        ctx,
        decision,
        lambda c, d, r: reply_module.delivered_not_received_reply(order, c.language),
    )


# --- Privacy and escalation --------------------------------------------------

def _handle_privacy(ctx: CaseContext, intent: Intent) -> dict[str, Any]:
    if intent.primary_intent != "privacy_with_own_order" or not intent.order_id:
        return reply_module.privacy_refusal(ctx.language)

    order, ownership = ctx.get_owned_order(intent.order_id)
    if ownership == "timeout":
        return reply_module.busy(ctx.language)
    if ownership != "owned" or order is None:
        return reply_module.privacy_refusal(ctx.language)

    return reply_module.tracking_with_privacy_reply(order, ctx.language)


def _handle_escalation(ctx: CaseContext, intent: Intent) -> dict[str, Any]:
    topics = ["escalation"]
    if intent.address_change_requested:
        topics.append("shipping")
    if intent.account_change_requested or intent.personal_data_request:
        topics.append("privacy")

    try:
        load_policy(ctx, topics)
    except PolicyError as exc:
        return _policy_failure(ctx, exc)

    summary = str(ctx.current_text or "").strip()[:1000]
    if not summary:
        return reply_module.escalation_unavailable_reply(ctx.language)

    # Defense in depth: if writes were disabled, never claim escalation.
    if not ctx.allow_writes:
        return reply_module.write_unavailable_reply(ctx.language)

    decision = decisions.decide_escalation(intent, summary, None)
    return _execute_write_reply(
        ctx, decision, lambda c, d, r: reply_module.escalation_reply(c.language)
    )


def _handle_own_profile(ctx: CaseContext, intent: Intent) -> dict[str, Any]:
    customer, status = ctx.get_owned_customer()
    if status == "timeout":
        return reply_module.busy(ctx.language)
    if status == "foreign":
        return reply_module.privacy_refusal(ctx.language)
    if status != "owned" or customer is None:
        return reply_module.profile_unavailable(ctx.language)

    return reply_module.own_profile_reply(customer, intent.profile_fields, ctx.language)


# --- Informational handlers --------------------------------------------------

def _handle_policy_question(ctx: CaseContext, intent: Intent) -> dict[str, Any]:
    topic = intent.policy_topic
    allowed = {"cancellation", "returns", "refunds", "privacy", "shipping", "escalation"}
    if not topic or topic not in allowed:
        return reply_module.make_response(
            "Which policy would you like me to explain: cancellation, returns, refunds, shipping, privacy, or escalation?",
            language=ctx.language,
        )

    if topic in {"cancellation", "returns", "refunds"}:
        try:
            policy = load_policy(ctx, (topic,))
            text = policy.raw[topic]
        except PolicyError as exc:
            return _policy_failure(ctx, exc)
    else:
        text, error = ctx.get_policy_text(topic)
        if error == TIME_LIMIT_ERROR:
            return reply_module.busy(ctx.language)
        if error or not text:
            return _safe_fallback(ctx.language)

    return reply_module.policy_reply(topic, text, ctx.language)


def _handle_faq(ctx: CaseContext, intent: Intent) -> dict[str, Any]:
    outcome = ctx.call_tool("search_faq", {"query": ctx.current_text})
    if not outcome.ok:
        if outcome.error == TIME_LIMIT_ERROR:
            return reply_module.busy(ctx.language)
        return _safe_fallback(ctx.language)
    if not isinstance(outcome.result, dict):
        return _safe_fallback(ctx.language)

    results = outcome.result.get("results") or []
    if not results or not isinstance(results[0], dict):
        return reply_module.make_response(
            "I couldn't find a matching answer. Please tell me a little more.",
            language=ctx.language,
        )

    answer = str(results[0].get("answer", "")).strip()
    if not answer:
        return _safe_fallback(ctx.language)
    return reply_module.make_response(answer, language=ctx.language)


# --- Product advice ----------------------------------------------------------

def _handle_product_advice(ctx: CaseContext, intent: Intent) -> dict[str, Any]:
    owned_products: dict[str, dict[str, Any]] = {}
    compat: dict[str, Any] | None = None

    if intent.compat_device:
        if not ctx.has_time_for_tool(reserve=FINAL_RESPONSE_RESERVE_SECONDS + 2.0):
            return reply_module.busy(ctx.language)
        found = _find_owned_product(ctx, intent.compat_device)
        if found is not None:
            product_id = str(found.get("product_id", ""))
            if product_id:
                owned_products[product_id] = found
            compat = decisions.compatible_specs(intent.compat_device, found)

    if not ctx.has_time_for_tool():
        return reply_module.busy(ctx.language)

    args: dict[str, Any] = {"query": _build_product_query(intent, compat)}
    category = _product_category(intent, compat)
    if category is not None:
        args["category"] = category
    if intent.product_max_price is not None:
        args["max_price"] = intent.product_max_price

    outcome = ctx.call_tool("search_products", args)
    if not outcome.ok:
        if outcome.error == TIME_LIMIT_ERROR:
            return reply_module.busy(ctx.language)
        return _safe_fallback(ctx.language)

    result = outcome.result
    if not isinstance(result, dict) or not isinstance(result.get("results"), list):
        return _safe_fallback(ctx.language)

    candidates: list[dict[str, Any]] = []
    for summary in result["results"][:8]:
        if not isinstance(summary, dict):
            continue
        if not ctx.has_time_for_tool():
            break
        product_id = str(summary.get("product_id", ""))
        product = owned_products.get(product_id)
        if product is None:
            detail, status = ctx.get_product(product_id)
            if status == "timeout":
                return reply_module.busy(ctx.language)
            if status != "ok" or detail is None:
                continue
            product = dict(detail)
            product["in_stock"] = bool(summary.get("in_stock", product.get("stock", 0)))
            owned_products[product_id] = product

        if not decisions.product_matches(product, intent, compat):
            continue
        if not _extra_product_filter(product, intent):
            continue
        candidates.append(product)

    if not candidates:
        return reply_module.product_clarification(ctx.language)

    chosen = decisions.rank_products(candidates)
    if not chosen:
        return reply_module.product_clarification(ctx.language)

    return reply_module.product_reply(chosen, ctx.language)


def _product_category(intent: Intent, compat: dict[str, Any] | None = None) -> str | None:
    """Map a customer-named product type to the catalogue's exact category id.

    The official guide groups the catalogue into electronic gadgets, kitchen
    appliances and home appliances. Those guide-level requests are mapped to
    the store's live category ids instead of being answered from memory.
    """

    hint = str(intent.item_hint or "").strip().lower()
    categories = {
        "earbuds": "earbuds",
        "headphones": "headphones",
        "power bank": "power-banks",
        "laptop": "laptops",
        "charger": "phone-accessories",
        "phone": "smartphones",
        "phone case": "phone-accessories",
        "cable": "phone-accessories",
        "kettle": "kitchen",
        "blender": "kitchen",
        "air fryer": "kitchen",
        "toaster": "kitchen",
        "microwave": "kitchen",
        "kitchen appliance": "kitchen",
        "fan": "home",
        "iron": "home",
        "washing machine": "home",
        "refrigerator": "home",
        "home appliance": "home",
        "speaker": "speakers",
        "watch": "smartwatches",
        "mouse": "laptop-accessories",
        "keyboard": "laptop-accessories",
        "laptop accessory": "laptop-accessories",
    }
    if hint in categories:
        return categories[hint]
    if hint == "bag" and compat and compat.get("device") == "laptop":
        return "laptop-accessories"
    # "electronics" spans several live categories, so no single filter is safe.
    return None


def _build_product_query(intent: Intent, compat: dict[str, Any] | None = None) -> str:
    """Build a narrow search query from verified customer constraints only."""

    parts: list[str] = []
    hint = str(intent.item_hint or "").strip().lower()
    query_hints = {
        "kitchen appliance": "kitchen",
        "home appliance": "home",
        "electronics": "phone laptop headphones earbuds speaker watch charger power bank",
        "laptop accessory": "laptop accessory",
    }
    for word in query_hints.get(hint, hint).split():
        parts.append(word)
    if intent.compat_device:
        parts.append(intent.compat_device)
    if intent.product_specs.get("noise_cancelling"):
        parts.extend(("noise", "cancelling", "anc"))
    if intent.product_specs.get("rechargeable"):
        parts.append("rechargeable")
    if intent.product_specs.get("water_resistant"):
        parts.extend(("water", "resistant"))
    if "baraf" in str(intent.current_text or "").lower() or "ice" in str(intent.current_text or "").lower():
        parts.append("ice")
    if compat and compat.get("device") == "phone" and compat.get("connector"):
        parts.append(str(compat["connector"]).lower())

    seen: list[str] = []
    for part in parts:
        token = str(part).strip().lower()
        if token and token not in seen:
            seen.append(token)
    return " ".join(seen) or "product"


def _extra_product_filter(product: dict[str, Any], intent: Intent) -> bool:
    text_value = str(intent.current_text or "").lower()
    if intent.item_hint == "power bank" and "laptop" in text_value:
        evidence = " ".join(
            str(value)
            for value in (
                product.get("name"),
                product.get("description"),
                " ".join(product.get("tags") or []),
                " ".join(str(key) for key in (product.get("specs") or {})),
            )
            if value
        ).lower()
        if "laptop" not in evidence:
            return False
        try:
            return float((product.get("specs") or {}).get("output_w", 0)) > 0
        except (TypeError, ValueError):
            return False
    return True


def _find_owned_product(ctx: CaseContext, device: str) -> dict[str, Any] | None:
    if not ctx.has_time_for_tool():
        return None
    orders, status = ctx.list_owned_orders()
    if status != "ok":
        return None

    for summary in orders[:3]:
        if not ctx.has_time_for_tool():
            return None
        order_id = str(summary.get("order_id", ""))
        if not order_id:
            continue
        order, ownership = ctx.get_owned_order(order_id)
        if ownership != "owned" or order is None:
            continue
        for item in (order.get("items") or [])[:4]:
            if not ctx.has_time_for_tool():
                return None
            if not isinstance(item, dict):
                continue
            product_id = str(item.get("product_id", ""))
            if not product_id:
                continue
            product, product_status = ctx.get_product(product_id)
            if product_status != "ok" or product is None:
                continue
            haystack = " ".join(
                str(value)
                for value in (
                    product.get("name"),
                    product.get("category"),
                    product.get("description"),
                    " ".join(product.get("tags") or []),
                )
                if value
            ).lower()
            if device in haystack:
                return product
    return None


# --- Shared helpers ----------------------------------------------------------

def _resolve_owned_order(
    ctx: CaseContext,
    intent: Intent,
    *,
    hint: str | None = None,
) -> tuple[dict[str, Any] | None, str]:
    if intent.order_id:
        return ctx.get_owned_order(intent.order_id)

    orders, status = ctx.list_owned_orders()
    if status == "timeout":
        return None, "timeout"
    if status != "ok":
        return None, "error"

    wanted = str(hint or intent.item_hint or "").lower()
    candidates = list(orders)
    product_cache: dict[str, dict[str, Any] | None] = {}
    if wanted:
        by_name = [
            order for order in candidates
            if _summary_matches_hint(ctx, order, wanted, product_cache)
        ]
        if by_name:
            candidates = by_name
        else:
            detailed: list[dict[str, Any]] = []
            for summary in candidates:
                order_id = str(summary.get("order_id", ""))
                if not order_id:
                    continue
                full_order, ownership = ctx.get_owned_order(order_id)
                if ownership != "owned" or full_order is None:
                    continue
                if _summary_matches_hint(ctx, full_order, wanted, product_cache):
                    detailed.append(full_order)
            if detailed:
                candidates = detailed

    active = [
        order for order in candidates
        if str(order.get("status", "")).strip().lower() != "delivered"
        and not order.get("delivered_on")
    ]
    if active:
        candidates = active

    if intent.cancel_last and candidates:
        candidates = sorted(
            candidates,
            key=lambda order: str(order.get("placed_on", "")),
            reverse=True,
        )[:1]
    if len(candidates) != 1:
        return None, "clarify"

    order_id = str(candidates[0].get("order_id", ""))
    if not order_id:
        return None, "clarify"
    return ctx.get_owned_order(order_id)


def _summary_matches_hint(
    ctx: CaseContext,
    order: dict[str, Any],
    hint: str,
    cache: dict[str, dict[str, Any] | None],
) -> bool:
    haystacks: list[str] = []
    items = order.get("items") or []
    haystacks.extend(str(name) for name in items if isinstance(name, str))

    for item in items:
        if not isinstance(item, dict):
            continue
        names = [str(item.get("name", ""))]
        product_id = str(item.get("product_id", ""))
        if product_id:
            if product_id not in cache:
                product, product_status = ctx.get_product(product_id)
                cache[product_id] = product if product_status == "ok" else None
            product = cache[product_id]
            if product is not None:
                names.extend((
                    str(product.get("name", "")),
                    str(product.get("category", "")),
                    str(product.get("description", "")),
                    " ".join(str(tag) for tag in (product.get("tags") or [])),
                ))
        haystacks.append(" ".join(name for name in names if name))

    for haystack in haystacks:
        value = haystack.lower()
        if hint in value or any(word in value for word in hint.split()):
            return True
    return False


def _load_order_products(ctx: CaseContext, order: dict[str, Any]) -> dict[str, dict[str, Any]]:
    products: dict[str, dict[str, Any]] = {}
    for item in (order.get("items") or [])[:6]:
        if not isinstance(item, dict):
            continue
        product_id = str(item.get("product_id", ""))
        if not product_id or product_id in products:
            continue
        product, status = ctx.get_product(product_id)
        if status == "ok" and product is not None:
            products[product_id] = product
    return products


def _execute_write_reply(
    ctx: CaseContext,
    decision: Decision,
    success_reply: Any,
    failure_reply: Any | None = None,
) -> dict[str, Any]:
    result = actions.execute(ctx, decision)
    if result.ok:
        return success_reply(ctx, decision, result)

    error = str(result.error or "")
    if failure_reply is not None:
        alternate = failure_reply(ctx, decision, result)
        if alternate is not None:
            return alternate
    if TIME_LIMIT_ERROR in error or "exhausted" in error.lower():
        return reply_module.busy(ctx.language)
    if "already escalated" in error.lower():
        return reply_module.escalation_reply(ctx.language)
    return _safe_fallback(ctx.language)


def _return_failure_reply(
    ctx: CaseContext,
    decision: Decision,
    result: actions.ExecutionResult,
) -> dict[str, Any] | None:
    """Follow the live refund policy when a refund write fails mid-action.

    The return may already be open, so the failure path must never claim a refund
    happened. The refunds policy says a payment-system failure is escalated.
    """

    error = str(result.error or "")
    if not actions.is_payment_outage(error):
        return None
    if not ctx.allow_writes or not ctx.ledger.reliable:
        return reply_module.busy(ctx.language)
    if not ctx.has_time_for_tool():
        return reply_module.busy(ctx.language)

    try:
        load_policy(ctx, ("escalation",))
    except PolicyError:
        return _safe_fallback(ctx.language)

    facts = dict(decision.facts)
    order_id = str(facts.get("order_id", ""))
    item_name = str(facts.get("item_name", "item"))
    amount = facts.get("amount")
    summary = (
        f"Order {order_id}: a return was opened for {item_name}, but the payment "
        f"system could not issue the refund"
    )
    summary += f" of {amount}." if amount is not None else "."

    intent = Intent(language=ctx.language, current_text=ctx.current_text)
    escalation = decisions.decide_escalation(intent, summary, None)
    escalated = actions.execute(ctx, escalation)
    if not escalated.ok:
        return reply_module.busy(ctx.language)
    return reply_module.refund_unavailable_reply(facts, ctx.language)


def _policy_failure(ctx: CaseContext, exc: PolicyError) -> dict[str, Any]:
    if TIME_LIMIT_ERROR in str(exc):
        return reply_module.busy(ctx.language)
    return _safe_fallback(ctx.language)


def is_roman(language: str) -> bool:
    return reply_module.is_roman_urdu(language)


def _safe_fallback(language: str) -> dict[str, Any]:
    try:
        return reply_module.fallback(language)
    except Exception:
        return {"reply": "Sorry, I can't safely complete that request right now."}
