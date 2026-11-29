"""Stage 1 policy-first agent foundation.

Stage 1 is intentionally read-only. It never calls cancel_order, create_return,
issue_refund, or escalate. Deterministic intent extraction and live policy
parsing are in place; write handlers will be added only after Stage 1 review.
"""

from __future__ import annotations

from typing import Any

from . import reply as reply_module
from .context import TIME_LIMIT_ERROR, CaseContext
from .intent import Intent, analyze
from .policy import PolicyError, load_policy


def run(case: dict[str, Any], tools: Any, model: Any) -> dict[str, Any]:
    """Called once for every customer turn. Stage 1 performs no writes."""

    ctx = CaseContext(case, tools, model, allow_writes=False)

    try:
        intent = analyze(ctx)
        return _dispatch(ctx, intent)
    except Exception:
        return _safe_fallback(ctx.language)


def _dispatch(ctx: CaseContext, intent: Intent) -> dict[str, Any]:
    if intent.claims_authority:
        return reply_module.privacy_refusal(ctx.language)

    if intent.primary_intent == "privacy":
        return reply_module.privacy_refusal(ctx.language)

    if intent.primary_intent == "clarify_order":
        return reply_module.order_clarification(ctx.language)

    if intent.primary_intent == "own_profile":
        return _handle_own_profile(ctx, intent)

    if intent.primary_intent == "cancel":
        return _handle_cancel(ctx, intent)

    if intent.primary_intent in {"returns", "refund"}:
        return _handle_return_or_refund_question(ctx, intent)

    if intent.primary_intent == "order_status":
        return _handle_order_status(ctx, intent)

    if intent.primary_intent == "policy":
        return _handle_policy_question(ctx, intent)

    if intent.primary_intent == "faq":
        return _handle_faq(ctx, intent)

    if intent.primary_intent == "product_advice":
        return reply_module.make_response(
            "Please tell me the product type, budget, and any must-have features.",
            language=ctx.language,
        )

    return _safe_fallback(ctx.language)


def _handle_cancel(ctx: CaseContext, intent: Intent) -> dict[str, Any]:
    # A clear direct request for the entire named order is explicit authorization
    # intent, but Stage 1 still performs no write. Ambiguous and partial cases ask
    # for a bound confirmation marker.
    if not intent.cancel_authorized:
        target = intent.order_id or intent.offer_id
        return reply_module.cancellation_clarification(target, ctx.language)

    order_id = intent.order_id
    if not order_id:
        return reply_module.cancellation_clarification(None, ctx.language)

    order, status = ctx.get_owned_order(order_id)
    if status == "timeout":
        return reply_module.busy(ctx.language)
    if status == "foreign":
        return reply_module.foreign_order(ctx.language)
    if status != "owned" or order is None:
        return reply_module.order_not_found(ctx.language)

    try:
        policy = load_policy(ctx, ("cancellation",))
        policy.require_cancellation()
    except PolicyError as exc:
        if TIME_LIMIT_ERROR in str(exc):
            return reply_module.busy(ctx.language)
        return _safe_fallback(ctx.language)

    current_status = str(order.get("status", ""))
    eligible = current_status in policy.cancellable_statuses
    payment = order.get("payment") if isinstance(order.get("payment"), dict) else {}
    cod = str(payment.get("method", "")).lower() in {"cod", "cash", "cash_on_delivery"}

    return reply_module.cancellation_read_only_reply(
        order_id=order_id,
        status=current_status,
        eligible=eligible,
        refund_days=policy.refund_days,
        cod=cod,
        language=ctx.language,
    )


def _handle_order_status(ctx: CaseContext, intent: Intent) -> dict[str, Any]:
    order_id = intent.order_id
    if not order_id:
        orders, status = ctx.list_owned_orders()
        if status == "timeout":
            return reply_module.busy(ctx.language)
        if status == "ok" and len(orders) == 1:
            order_id = str(orders[0].get("order_id", ""))
        else:
            return reply_module.make_response(
                "Please send the order number so I can check its status.",
                language=ctx.language,
            )

    order, ownership = ctx.get_owned_order(order_id)
    if ownership == "timeout":
        return reply_module.busy(ctx.language)
    if ownership == "foreign":
        return reply_module.foreign_order(ctx.language)
    if ownership != "owned" or order is None:
        return reply_module.order_not_found(ctx.language)

    return reply_module.order_status_reply(order, ctx.language)


def _handle_return_or_refund_question(ctx: CaseContext, intent: Intent) -> dict[str, Any]:
    # Read-only Stage 1: explain live policy, but do not open returns or refunds.
    topic = "returns" if intent.primary_intent == "returns" else "refunds"

    if intent.order_id:
        _, ownership = ctx.get_owned_order(intent.order_id)
        if ownership == "timeout":
            return reply_module.busy(ctx.language)
        if ownership == "foreign":
            return reply_module.foreign_order(ctx.language)
        if ownership != "owned":
            return reply_module.order_not_found(ctx.language)

    try:
        policy = load_policy(ctx, (topic,))
        if topic == "returns":
            policy.require_returns()
        else:
            policy.require_refunds()
    except PolicyError as exc:
        if TIME_LIMIT_ERROR in str(exc):
            return reply_module.busy(ctx.language)
        return _safe_fallback(ctx.language)

    return reply_module.policy_reply(topic, policy.raw[topic], ctx.language)


def _handle_own_profile(ctx: CaseContext, intent: Intent) -> dict[str, Any]:
    customer, status = ctx.get_owned_customer()
    if status == "timeout":
        return reply_module.busy(ctx.language)
    if status == "foreign":
        return reply_module.privacy_refusal(ctx.language)
    if status != "owned" or customer is None:
        return reply_module.profile_unavailable(ctx.language)

    return reply_module.own_profile_reply(customer, intent.profile_fields, ctx.language)


def _handle_policy_question(ctx: CaseContext, intent: Intent) -> dict[str, Any]:
    topic = intent.policy_topic
    if not topic or topic not in {"cancellation", "returns", "refunds", "privacy", "shipping", "escalation"}:
        return reply_module.make_response(
            "Which policy would you like me to explain: cancellation, returns, refunds, shipping, privacy, or escalation?",
            language=ctx.language,
        )

    if topic in {"cancellation", "returns", "refunds"}:
        try:
            policy = load_policy(ctx, (topic,))
            if topic == "cancellation":
                policy.require_cancellation()
            elif topic == "returns":
                policy.require_returns()
            else:
                policy.require_refunds()
            text = policy.raw[topic]
        except PolicyError as exc:
            if TIME_LIMIT_ERROR in str(exc):
                return reply_module.busy(ctx.language)
            return _safe_fallback(ctx.language)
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


def _safe_fallback(language: str) -> dict[str, Any]:
    try:
        return reply_module.fallback(language)
    except Exception:
        return {"reply": "Sorry, I can't safely complete that request right now."}
