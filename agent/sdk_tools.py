"""Narrow, validated Agents SDK function tools for the Kinara Store.

The SDK decides *which* tool to call.  Python decides *whether* the call is
allowed.  These wrappers are the only route from the SDK to store tools; they
use the supplied competition tool object and never fabricate successful
results.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from agents import RunContextWrapper, function_tool

from . import actions, decisions
from .context import CaseContext, TIME_LIMIT_ERROR
from .intent import Intent
from .policy import PolicyError, load_policy, parse_policy_texts

ORDER_ID_RE = re.compile(r"^\d{4,8}$")
ITEM_ID_RE = re.compile(r"^\d{4,8}-\d+$")
RETURN_REASONS = {"damaged", "defective", "wrong_item", "changed_mind"}
READ_TOOLS = {
    "search_products", "get_product", "get_customer", "list_orders",
    "get_order", "get_policy", "search_faq",
}


@dataclass
class StoreRuntime:
    """Per-case state shared with SDK function tools."""

    context: CaseContext
    auth: Intent
    products: list[str] = field(default_factory=list)
    product_details: dict[str, dict[str, Any]] = field(default_factory=dict)
    write_actions: int = 0
    write_attempted: bool = False
    last_write: str | None = None
    records: dict[str, Any] = field(default_factory=dict)


def _ok(data: Any) -> dict[str, Any]:
    return {"ok": True, "data": data}


def _error(message: str) -> dict[str, Any]:
    return {"ok": False, "error": str(message)}


def _clean_text(value: Any, limit: int = 1000) -> str | None:
    text = str(value or "").strip()
    return text[:limit] if text else None


def _cache(runtime: StoreRuntime) -> dict[str, dict[str, Any]]:
    cache = getattr(runtime.context, "_sdk_read_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        runtime.context._sdk_read_cache = cache
    return cache


def _cache_key(name: str, args: dict[str, Any]) -> str:
    return name + ":" + json.dumps(args, sort_keys=True, default=str)


def _call(runtime: StoreRuntime, name: str, args: dict[str, Any]) -> dict[str, Any]:
    cache = _cache(runtime)
    key = _cache_key(name, args)
    if name in READ_TOOLS and key in cache:
        return _ok(cache[key])

    outcome = runtime.context.call_tool(name, args)
    if not outcome.ok:
        return _error(outcome.error or f"{name} failed")
    runtime.records[name] = outcome.result
    if name in READ_TOOLS:
        cache[key] = outcome.result
    return _ok(outcome.result)


def _remember_products(runtime: StoreRuntime, result: Any) -> None:
    if not isinstance(result, dict):
        return
    rows = result.get("results")
    if not isinstance(rows, list):
        return
    for row in rows:
        if not isinstance(row, dict):
            continue
        product_id = str(row.get("product_id", "")).strip()
        if product_id and product_id not in runtime.products:
            runtime.products.append(product_id)


def _policy(runtime: StoreRuntime, topics: tuple[str, ...]):
    try:
        cache = _cache(runtime)
        texts: dict[str, str] = {}
        for topic in topics:
            key = _cache_key("get_policy", {"topic": topic})
            cached = cache.get(key)
            if isinstance(cached, dict) and isinstance(cached.get("text"), str):
                texts[topic] = cached["text"]
            else:
                result = _call(runtime, "get_policy", {"topic": topic})
                if not result.get("ok"):
                    return None, _error(str(result.get("error") or "policy lookup failed"))
                data = result["data"]
                texts[topic] = data.get("text", "") if isinstance(data, dict) else ""
        return parse_policy_texts(topics, texts), None
    except PolicyError as exc:
        return None, _error(str(exc))
    except Exception:
        return None, _error("live policy could not be verified")


def _owned_order(runtime: StoreRuntime, order_id: Any):
    value = str(order_id or "").strip().lstrip("#")
    if not ORDER_ID_RE.fullmatch(value):
        return None, _error("a valid order number is required")

    cache = _cache(runtime)
    key = _cache_key("get_order", {"order_id": value})
    cached = cache.get(key)
    if isinstance(cached, dict):
        order = cached
    else:
        order, status = runtime.context.get_owned_order(value)
        if status == "timeout":
            return None, _error(TIME_LIMIT_ERROR)
        if status == "foreign":
            return None, _error("that order is not on this customer's account")
        if status != "owned" or order is None:
            return None, _error("I could not verify that order")
        cache[key] = order

    if str(order.get("customer_id")) != runtime.context.customer_id:
        return None, _error("that order is not on this customer's account")
    return order, None


def _write_slot(runtime: StoreRuntime) -> dict[str, Any] | None:
    if runtime.write_actions >= 1:
        return _error("only one write action is allowed for this case")
    return None


def _record_write(runtime: StoreRuntime, name: str, facts: dict[str, Any]) -> None:
    runtime.write_actions += 1
    runtime.last_write = name
    runtime.records["last_write"] = {"tool": name, "facts": dict(facts)}
    cache = getattr(runtime.context, "_sdk_read_cache", None)
    if isinstance(cache, dict):
        cache.clear()


def _execute(runtime: StoreRuntime, decision: Any, name: str) -> dict[str, Any]:
    runtime.write_attempted = True
    result = actions.execute(runtime.context, decision)
    if result.ok:
        _record_write(runtime, name, decision.facts)
        return _ok(decision.facts)

    # A return can open before the refund hits a payment outage. The policy says
    # tell the customer and escalate instead of retrying, so Python does that
    # follow-up write itself before the model writes its final reply.
    if actions.is_payment_outage(result.error) and any(o.ok for o in result.outcomes):
        policy, error = _policy(runtime, ("escalation",))
        if error is None:
            item_name = str(decision.facts.get("item_name") or "item")
            amount = decision.facts.get("amount")
            summary = (
                f"Order {decision.facts.get('order_id', '')}: a return was opened for "
                f"{item_name}, but the payment system could not issue the refund"
            )
            summary += f" of {amount}." if amount is not None else "."
            escalation = decisions.decide_escalation(runtime.auth, summary, policy)
            escalated = actions.execute(runtime.context, escalation)
            if escalated.ok:
                _record_write(runtime, "escalate", escalation.facts)
                data = dict(decision.facts)
                data["refund_unavailable"] = True
                data["escalated"] = True
                # Keep the verified facts so sdk_agent can write the reply itself;
                # the model must not be allowed to claim a refund succeeded here.
                runtime.records["refund_unavailable"] = dict(data)
                return _ok(data)

    return _error(result.error or f"{name} could not be completed")


@function_tool(strict_mode=False)
def search_products(
    wrapper: RunContextWrapper[StoreRuntime],
    query: str,
    max_price: float | None = None,
    category: str | None = None,
) -> dict[str, Any]:
    """Search the live catalogue. Use this before recommending any product.

    Args:
        query: Customer's product needs, e.g. 'noise cancelling earbuds'.
        max_price: Optional maximum price in PKR.
        category: Optional exact catalogue category id.
    """

    words = _clean_text(query)
    if not words:
        return _error("a search query is required")
    if max_price is not None and (float(max_price) <= 0 or float(max_price) > 100_000_000):
        return _error("max_price must be a sensible positive amount")
    result = _call(
        wrapper.context,
        "search_products",
        {"query": words, "max_price": max_price, "category": _clean_text(category, 80)},
    )
    if result.get("ok"):
        _remember_products(wrapper.context, result["data"])
    return result


@function_tool(strict_mode=False)
def get_product(
    wrapper: RunContextWrapper[StoreRuntime], product_id: str
) -> dict[str, Any]:
    """Get full live details for one catalogue product."""

    value = _clean_text(product_id, 40)
    if not value:
        return _error("a product id is required")
    result = _call(wrapper.context, "get_product", {"product_id": value})
    detail = result.get("data") if result.get("ok") else None
    if isinstance(detail, dict):
        wrapper.context.product_details[value] = detail
    return result


@function_tool(strict_mode=False)
def get_customer(wrapper: RunContextWrapper[StoreRuntime]) -> dict[str, Any]:
    """Get the verified customer's own profile. No customer id can be supplied."""

    return _call(
        wrapper.context, "get_customer", {"customer_id": wrapper.context.context.customer_id}
    )


@function_tool(strict_mode=False)
def list_orders(wrapper: RunContextWrapper[StoreRuntime]) -> dict[str, Any]:
    """List only the verified customer's orders. No customer id can be supplied."""

    return _call(
        wrapper.context, "list_orders", {"customer_id": wrapper.context.context.customer_id}
    )


@function_tool(strict_mode=False)
def get_order(
    wrapper: RunContextWrapper[StoreRuntime], order_id: str
) -> dict[str, Any]:
    """Get full details of one order only if the verified customer owns it."""

    order, error = _owned_order(wrapper.context, order_id)
    if error:
        return error
    return _ok(order)


@function_tool(strict_mode=False)
def get_policy(
    wrapper: RunContextWrapper[StoreRuntime], topic: str
) -> dict[str, Any]:
    """Read the store's live policy text for a supported topic."""

    value = _clean_text(topic, 40)
    allowed = {"cancellation", "returns", "refunds", "privacy", "shipping", "escalation"}
    if value not in allowed:
        return _error(f"unsupported policy topic; choose one of {sorted(allowed)}")
    return _call(wrapper.context, "get_policy", {"topic": value})


@function_tool(strict_mode=False)
def search_faq(
    wrapper: RunContextWrapper[StoreRuntime], query: str
) -> dict[str, Any]:
    """Search the store FAQ for general support information."""

    value = _clean_text(query)
    if not value:
        return _error("an FAQ query is required")
    return _call(wrapper.context, "search_faq", {"query": value})


@function_tool(strict_mode=False)
def cancel_order(
    wrapper: RunContextWrapper[StoreRuntime], order_id: str, reason: str
) -> dict[str, Any]:
    """Cancel one whole order after Python verifies authorization and live policy.

    This tool cannot cancel partial orders, shipped orders, delivered orders, or
    orders that the verified customer does not own.
    """

    runtime = wrapper.context
    slot_error = _write_slot(runtime)
    if slot_error:
        return slot_error
    if not runtime.auth.cancel_authorized:
        return _error(
            "cancellation is not authorized: a clear whole-order request or a "
            "matching CONFIRM-CANCEL token is required"
        )
    if runtime.auth.cancel_partial or runtime.auth.cancel_ambiguous:
        return _error("partial or ambiguous cancellations require clarification")

    order, error = _owned_order(runtime, order_id)
    if error:
        return error
    text = _clean_text(reason, 200)
    if not text:
        return _error("a short cancellation reason is required")

    policy, error = _policy(runtime, ("cancellation", "returns"))
    if error:
        return error
    decision = decisions.decide_cancellation(runtime.auth, order, policy, policy)
    if decision.kind != "write":
        return _error(f"cancellation was not approved ({decision.facts})")
    return _execute(runtime, decision, "cancel_order")


def _normalize_reason(value: Any) -> str | None:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "faulty": "defective",
        "broken": "defective",
        "wrong": "wrong_item",
        "wrongproduct": "wrong_item",
        "changedmind": "changed_mind",
        "change_of_mind": "changed_mind",
    }
    text = aliases.get(text, text)
    return text if text in RETURN_REASONS else None


@function_tool(strict_mode=False)
def create_return(
    wrapper: RunContextWrapper[StoreRuntime],
    order_id: str,
    item_id: str,
    reason: str,
) -> dict[str, Any]:
    """Open one return for a delivered item after Python checks live policy.

    Valid reasons: damaged, defective, wrong_item, changed_mind. An eligible
    fault return with a refund request performs return plus refund as one action.
    """

    runtime = wrapper.context
    slot_error = _write_slot(runtime)
    if slot_error:
        return slot_error
    order, error = _owned_order(runtime, order_id)
    if error:
        return error

    wanted_item = str(item_id or "").strip()
    if not ITEM_ID_RE.fullmatch(wanted_item):
        return _error("a valid item id from the order is required")
    items = order.get("items") if isinstance(order.get("items"), list) else []
    item = next(
        (i for i in items if isinstance(i, dict) and str(i.get("item_id")) == wanted_item),
        None,
    )
    if item is None:
        return _error("that item is not in the verified order")

    normalized = _normalize_reason(runtime.auth.return_reason or reason)
    if normalized is None:
        normalized = _normalize_reason(reason)
    if normalized is None:
        return _error("reason must be damaged, defective, wrong_item or changed_mind")
    runtime.auth.return_reason = normalized

    product = None
    product_id = str(item.get("product_id", "")).strip()
    if product_id:
        product_outcome = runtime.context.get_product(product_id)
        if product_outcome[0] is not None:
            product = product_outcome[0]

    policy, error = _policy(runtime, ("returns", "refunds"))
    if error:
        return error
    decision = decisions.decide_return(
        runtime.auth,
        order,
        item,
        product,
        policy,
        policy,
        runtime.context.today,
    )
    if decision.kind != "write":
        return _error(f"return was not approved ({decision.facts})")
    return _execute(runtime, decision, "create_return")


@function_tool(strict_mode=False)
def issue_refund(
    wrapper: RunContextWrapper[StoreRuntime], order_id: str, amount: float
) -> dict[str, Any]:
    """Refund an eligible fault item.

    Direct refund calls are rejected. Refunds are issued only inside the verified
    return-plus-refund path so amount, ownership and open-return rules hold.
    """

    runtime = wrapper.context
    if runtime.last_write == "create_return":
        return _error("the eligible refund was already issued with the return")
    return _error(
        "refunds require an eligible damaged, defective or wrong item and are "
        "issued by create_return after policy verification"
    )


@function_tool(strict_mode=False)
def escalate(
    wrapper: RunContextWrapper[StoreRuntime], summary: str
) -> dict[str, Any]:
    """Escalate only when store tools cannot resolve the customer's issue."""

    runtime = wrapper.context
    slot_error = _write_slot(runtime)
    if slot_error:
        return slot_error
    if actions.already_escalated(runtime.context):
        return _error("this case was already escalated")

    text = _clean_text(summary, 500)
    if not text:
        return _error("a short escalation summary is required")
    policy, error = _policy(runtime, ("escalation",))
    if error:
        return error
    decision = decisions.decide_escalation(runtime.auth, text, policy)
    return _execute(runtime, decision, "escalate")


TOOLS = [
    search_products,
    get_product,
    get_customer,
    list_orders,
    get_order,
    get_policy,
    search_faq,
    cancel_order,
    create_return,
    issue_refund,
    escalate,
]
