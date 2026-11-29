"""Pure Stage 2 decision layer.

This module never calls tools, reads policy, or performs writes. It turns
verified facts from the caller into structured decisions that agent.actions is
the only module allowed to execute.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Iterable, Mapping

from .intent import Intent
from .policy import PolicyBundle

FAULT_REASONS = ("damaged", "defective", "wrong_item")


@dataclass(frozen=True)
class WriteStep:
    tool: str
    args: dict[str, Any]


@dataclass
class Decision:
    kind: str
    facts: dict[str, Any] = field(default_factory=dict)
    write_steps: tuple[WriteStep, ...] = ()
    verify: dict[str, Any] | None = None
    summary: str = ""


def days_since(today: Any, iso_day: Any) -> int | None:
    if not iso_day or not today:
        return None
    try:
        return (date.fromisoformat(str(today)) - date.fromisoformat(str(iso_day))).days
    except (TypeError, ValueError):
        return None


def _reason_from_text(text: str) -> str:
    value = str(text or "").lower()
    if "mistake" in value or "galat" in value:
        return "placed by mistake"
    if "don't need" in value or "do not need" in value or "zaroorat nahi" in value:
        return "no longer needed"
    return "customer request"


def decide_cancellation(
    intent: Intent,
    order: dict[str, Any] | None,
    policy: PolicyBundle,
    returns_policy: PolicyBundle | None = None,
) -> Decision:
    """Decide cancellation from verified ownership and live policy only."""

    target = intent.order_id or intent.offer_id
    if not intent.cancel_authorized:
        return Decision("confirm", facts={"order_id": target})

    if order is None:
        return Decision("deny", facts={"reason": "not_found", "order_id": target})

    status = str(order.get("status", "")).strip()
    statuses = policy.cancellable_statuses or ()
    if status not in statuses:
        return Decision(
            "deny",
            facts={
                "reason": "status",
                "order_id": str(order.get("order_id", "")),
                "status": status,
                "return_window": (
                    returns_policy.return_window_days if returns_policy is not None else None
                ),
            },
        )

    payment = order.get("payment") if isinstance(order.get("payment"), dict) else {}
    method = str(payment.get("method", "")).lower()
    cod = method in {"cod", "cash", "cash_on_delivery"}

    return Decision(
        "write",
        facts={
            "order_id": str(order.get("order_id", "")),
            "status": status,
            "cod": cod,
            "refund_days": policy.refund_days,
            "automatic_refund": policy.cancellation_auto_refund,
        },
        write_steps=(
            WriteStep(
                "cancel_order",
                {
                    "order_id": str(order.get("order_id", "")),
                    "reason": _reason_from_text(intent.current_text),
                },
            ),
        ),
        verify={"kind": "cancelled", "order_id": str(order.get("order_id", ""))},
    )


def decide_return(
    intent: Intent,
    order: dict[str, Any],
    item: dict[str, Any] | None,
    product: dict[str, Any] | None,
    returns_policy: PolicyBundle,
    refunds_policy: PolicyBundle,
    today: Any,
) -> Decision:
    """Decide a return/refund from live windows, product facts, and item price."""

    order_id = str(order.get("order_id", ""))

    if item is None:
        return Decision("need_item", facts={"order_id": order_id})

    reason = intent.return_reason or "changed_mind"
    items = order.get("items") if isinstance(order.get("items"), list) else []
    if len(items) > 1 and intent.item_hint is None and reason == "changed_mind":
        return Decision("need_item", facts={"order_id": order_id})

    open_returns = [
        ret for ret in (order.get("returns") or [])
        if isinstance(ret, dict)
        and str(ret.get("item_id")) == str(item.get("item_id"))
        and str(ret.get("status")) == "open"
    ]
    if open_returns:
        return Decision("deny", facts={"reason": "duplicate", "order_id": order_id})

    if str(order.get("status", "")).strip() != "delivered" or not order.get("delivered_on"):
        return Decision("deny", facts={"reason": "not_delivered", "order_id": order_id})

    elapsed = days_since(today, order.get("delivered_on"))
    if elapsed is None:
        return Decision("deny", facts={"reason": "bad_date", "order_id": order_id})

    if reason in FAULT_REASONS:
        window = returns_policy.fault_window_days
        final_sale_allowed = returns_policy.fault_final_sale_allowed is True
    else:
        window = returns_policy.return_window_days
        final_sale_allowed = not (
            bool(product and product.get("final_sale"))
            and returns_policy.final_sale_change_of_mind_blocked is True
        )

    if window is None or elapsed > window:
        return Decision(
            "deny",
            facts={"reason": "window", "order_id": order_id, "window": window, "reason_code": reason},
        )

    if not final_sale_allowed:
        return Decision(
            "deny",
            facts={
                "reason": "final_sale",
                "order_id": order_id,
                "final_sale_reason": str((product or {}).get("final_sale_reason") or "final sale"),
            },
        )

    item_id = str(item.get("item_id", ""))
    item_name = str(item.get("name") or (product or {}).get("name") or "item")
    step = WriteStep(
        "create_return",
        {"order_id": order_id, "item_id": item_id, "reason": reason},
    )
    facts: dict[str, Any] = {
        "order_id": order_id,
        "item_id": item_id,
        "item_name": item_name,
        "reason": reason,
        "replacement": intent.wants_replacement or intent.wants_refund is False,
    }

    refundable_now = _refundable_amount(order)
    amount = int(item.get("unit_price", 0)) * int(item.get("qty", 1))
    if amount > refundable_now:
        amount = refundable_now

    wants_refund = intent.wants_refund is True and not facts["replacement"]
    fault_refund_allowed = (
        reason in FAULT_REASONS
        and refunds_policy.refund_fault_items_only is True
        and refunds_policy.refund_requires_open_return is True
        and refunds_policy.refund_item_price_limit is True
    )

    if wants_refund and fault_refund_allowed and amount > 0:
        facts["amount"] = amount
        return Decision(
            "write",
            facts=facts,
            write_steps=(
                step,
                WriteStep("issue_refund", {"order_id": order_id, "amount": amount}),
            ),
            verify={"kind": "return_refund", "order_id": order_id, "item_id": item_id, "amount": amount},
        )

    return Decision(
        "write",
        facts=facts,
        write_steps=(step,),
        verify={"kind": "return", "order_id": order_id, "item_id": item_id},
    )


def _refundable_amount(order: Mapping[str, Any]) -> int:
    payment = order.get("payment")
    if not isinstance(payment, dict):
        return 0
    try:
        paid = int(payment.get("amount_paid", 0))
        already = int(payment.get("refunded", 0))
    except (TypeError, ValueError):
        return 0
    return max(0, paid - already)


# Reserved for Stage 2 decision paths. Stage 1 handles delay-refund denials in main.
def decide_delay_refund(intent: Intent, policy: PolicyBundle) -> Decision:
    if intent.delivery_delay and intent.wants_refund is True:
        return Decision("deny", facts={"reason": "delay"})
    return Decision("reply", facts={"topic": "refunds"})


def decide_escalation(intent: Intent, summary: str, policy: PolicyBundle) -> Decision:
    return Decision(
        "write",
        facts={"summary": summary},
        write_steps=(WriteStep("escalate", {"summary": summary[:1000]}),),
        verify={"kind": "escalate"},
        summary=summary,
    )


def product_matches(
    product: Mapping[str, Any],
    intent: Intent,
    compat: Mapping[str, Any] | None,
) -> bool:
    """Apply only constraints extracted from the customer's own request."""

    if not bool(product.get("in_stock", product.get("stock", 0))):
        return False
    if not _product_class_matches(product, intent, compat):
        return False

    try:
        price = float(product.get("price", 0))
    except (TypeError, ValueError):
        return False
    if intent.product_max_price is not None and price > intent.product_max_price:
        return False

    specs = product.get("specs") if isinstance(product.get("specs"), dict) else {}
    for key, minimum in intent.product_spec_min.items():
        try:
            if float(specs.get(key, 0)) < minimum:
                return False
        except (TypeError, ValueError):
            return False
    for key, maximum in intent.product_spec_max.items():
        try:
            if float(specs.get(key, 0)) > maximum:
                return False
        except (TypeError, ValueError):
            return False
    for key, expected in intent.product_specs.items():
        if bool(specs.get(key)) is not expected:
            return False

    if compat:
        if compat.get("device") == "phone":
            model = str(compat.get("model", "")).strip()
            compatible_with = specs.get("compatible_with")
            names = [
                str(name).strip()
                for name in (compatible_with if isinstance(compatible_with, list) else [])
            ]
            wanted_connector = str(compat.get("connector", "")).strip().lower()
            connector_ok = bool(
                wanted_connector
                and str(specs.get("connector", "")).strip().lower() == wanted_connector
            )
            model_ok = bool(model and model in names)
            if not connector_ok and not model_ok:
                return False
        elif compat.get("device") == "laptop":
            try:
                needed = float(compat.get("screen_in", 0))
            except (TypeError, ValueError):
                return False
            try:
                fitted = float(specs.get("fits_screen_in", 0))
            except (TypeError, ValueError):
                return False
            if needed <= 0 or fitted < needed:
                return False

    return True


def _product_class_matches(
    product: Mapping[str, Any],
    intent: Intent,
    compat: Mapping[str, Any] | None,
) -> bool:
    """Check the product type named by the customer against live product data."""

    hint = str(intent.item_hint or "").strip().lower()
    if not hint:
        return True

    category = str(product.get("category", "")).strip().lower()
    haystack = " ".join(
        str(value)
        for value in (
            product.get("name"),
            product.get("description"),
            " ".join(str(tag) for tag in (product.get("tags") or [])),
        )
        if value
    ).lower()

    if hint == "earbuds":
        return category == "earbuds"
    if hint == "headphones":
        return category == "headphones"
    if hint == "charger":
        return category == "phone-accessories" and "charger" in haystack
    if hint == "fan":
        return category == "home" and "fan" in haystack
    if hint == "blender":
        return category == "kitchen" and "blender" in haystack
    if hint == "kettle":
        return category == "kitchen" and "kettle" in haystack
    if hint == "power bank":
        return category == "power-banks"
    if hint == "laptop":
        return category == "laptops"
    if hint == "speaker":
        return category == "speakers"
    if hint == "watch":
        return category in {"smartwatches", "watches"}
    if hint == "bag":
        if compat and compat.get("device") == "laptop":
            return category == "laptop-accessories" and any(
                word in haystack for word in ("bag", "backpack", "sleeve")
            )
        return "bag" in haystack

    # Guide-level domains and the concrete appliance types named in the guide.
    electronic_categories = {
        "smartphones", "laptops", "earbuds", "headphones", "speakers",
        "smartwatches", "watches", "power-banks", "phone-accessories",
        "laptop-accessories",
    }
    if hint == "electronics":
        return category in electronic_categories
    if hint == "kitchen appliance":
        return category == "kitchen"
    if hint == "home appliance":
        return category == "home"
    if hint in {"air fryer", "toaster", "microwave"}:
        return category == "kitchen" and hint in haystack
    if hint in {"iron", "washing machine", "refrigerator"}:
        return category == "home" and hint in haystack
    if hint == "phone":
        return category == "smartphones"
    if hint == "phone case":
        return category == "phone-accessories" and "case" in haystack
    if hint == "cable":
        return category == "phone-accessories" and "cable" in haystack
    if hint == "laptop accessory":
        return category == "laptop-accessories"
    if hint in {"mouse", "keyboard"}:
        return category == "laptop-accessories" and hint in haystack
    return True


def compatible_specs(device: str | None, owned_product: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not device or not owned_product:
        return None
    specs = owned_product.get("specs") if isinstance(owned_product.get("specs"), dict) else {}
    if device == "phone" and specs.get("connector"):
        return {
            "device": "phone",
            "connector": specs.get("connector"),
            "model": str(owned_product.get("name", "")).strip(),
        }
    if device == "laptop" and specs.get("screen_in") is not None:
        return {"device": "laptop", "screen_in": specs.get("screen_in")}
    return None


def choose_item(
    order: dict[str, Any],
    intent: Intent,
    products_by_id: Mapping[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """Choose the item named by the customer without inventing an item ID."""

    items = [i for i in (order.get("items") or []) if isinstance(i, dict)]
    if len(items) == 1:
        return items[0]

    hint = (intent.item_hint or "").lower()
    if not hint:
        return None

    matches: list[dict[str, Any]] = []
    for item in items:
        product = products_by_id.get(str(item.get("product_id", "")), {})
        haystack = " ".join(
            str(value)
            for value in (
                item.get("name"), product.get("name"), product.get("category"),
                product.get("description"), " ".join(product.get("tags") or []),
            )
            if value
        ).lower()
        if hint in haystack or any(word in haystack for word in hint.split()):
            matches.append(item)

    return matches[0] if len(matches) == 1 else None


def rank_products(products: Iterable[Mapping[str, Any]]) -> list[str]:
    """Rank in-stock candidates by rating, then price, without policy assumptions."""

    def score(product: Mapping[str, Any]) -> tuple[float, float]:
        try:
            rating = float(product.get("rating") or 0)
        except (TypeError, ValueError):
            rating = 0.0
        try:
            price = float(product.get("price") or 0)
        except (TypeError, ValueError):
            price = 0.0
        return (-rating, price)

    ordered = sorted(products, key=score)
    seen: list[str] = []
    for product in ordered:
        product_id = str(product.get("product_id", ""))
        if product_id and product_id not in seen:
            seen.append(product_id)
    return seen[:3]
