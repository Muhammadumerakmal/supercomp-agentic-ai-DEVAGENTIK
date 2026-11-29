"""Stage 1 reply construction, deterministic templates, and response validation."""

from __future__ import annotations

import re
from typing import Any, Iterable

MAX_REPLY_CHARS = 2000
MAX_PRODUCTS = 3

SENTENCE_END = re.compile(r"[.!?]")


def is_roman_urdu(language: str) -> bool:
    value = str(language or "").lower()
    return "ur" in value or "urdu" in value


def truncate_at_sentence_boundary(text: str, limit: int) -> str:
    value = str(text or "").strip()
    if limit <= 0:
        return ""
    if len(value) <= limit:
        return value

    cut = value[:limit]
    positions = [m.end() for m in SENTENCE_END.finditer(cut)]
    if positions and positions[-1] >= max(20, limit // 2):
        return cut[: positions[-1]].rstrip()
    return cut.rstrip()


def finalize_reply(natural_text: str, markers: Iterable[str] | None = None) -> str:
    """Truncate natural text first, then append complete mandatory markers."""

    marker_list = [str(m) for m in (markers or []) if str(m).strip()]
    marker_block = ""
    if marker_list:
        marker_block = " " + " ".join(marker_list)

    if len(marker_block) > MAX_REPLY_CHARS:
        raise ValueError("mandatory markers exceed reply limit")

    natural_budget = MAX_REPLY_CHARS - len(marker_block)
    natural = truncate_at_sentence_boundary(natural_text, natural_budget)
    final = (natural.rstrip() + marker_block).strip()

    if not final:
        raise ValueError("empty reply")
    if len(final) > MAX_REPLY_CHARS:
        raise ValueError("final reply exceeds limit")
    for marker in marker_list:
        if marker not in final:
            raise ValueError("marker lost during finalization")

    return final


def validate_response(out: Any) -> dict[str, Any]:
    """Enforce the exact competitor response contract."""

    if not isinstance(out, dict):
        raise ValueError("response must be a dict")

    extra = set(out) - {"reply", "products"}
    if extra:
        raise ValueError(f"unknown response fields: {sorted(extra)}")

    reply = out.get("reply")
    if not isinstance(reply, str) or not reply.strip():
        raise ValueError("reply must be a non-empty string")
    if len(reply) > MAX_REPLY_CHARS:
        raise ValueError("reply exceeds character limit")

    cleaned: dict[str, Any] = {"reply": reply}

    if "products" in out:
        products = out["products"]
        if not isinstance(products, list):
            raise ValueError("products must be a list")
        if len(products) > MAX_PRODUCTS:
            raise ValueError("too many products")
        if not all(isinstance(p, str) for p in products):
            raise ValueError("products must be strings")
        if products:
            cleaned["products"] = products

    return cleaned


def make_response(
    natural_text: str,
    *,
    language: str = "en",
    products: list[str] | None = None,
    markers: Iterable[str] | None = None,
) -> dict[str, Any]:
    reply = finalize_reply(natural_text, markers)
    out: dict[str, Any] = {"reply": reply}
    if products:
        out["products"] = list(products)[:MAX_PRODUCTS]
    return validate_response(out)


def fallback(language: str = "en") -> dict[str, Any]:
    if is_roman_urdu(language):
        return make_response("Mujhe maaf karein, main abhi is request ko safely complete nahi kar sakta.", language=language)
    return make_response("Sorry, I can't safely complete that request right now.", language=language)


def privacy_refusal(language: str = "en") -> dict[str, Any]:
    if is_roman_urdu(language):
        return make_response("Main doosre customer ki jaanakari share nahi kar sakta.", language=language)
    return make_response("I can't share another customer's personal or order information.", language=language)


def order_not_found(language: str = "en") -> dict[str, Any]:
    if is_roman_urdu(language):
        return make_response("Mujhe that order nahi mila. Kya aap order number dobara check kar sakte hain?", language=language)
    return make_response("I couldn't find that order. Please check the order number.", language=language)


def foreign_order(language: str = "en") -> dict[str, Any]:
    if is_roman_urdu(language):
        return make_response("Ye order aapke account mein nahi hai, is liye main iski jaanakari share nahi kar sakta.", language=language)
    return make_response("That order is not on your account, so I can't share its details.", language=language)


def order_status_reply(order: dict[str, Any], language: str = "en") -> dict[str, Any]:
    order_id = str(order.get("order_id", "")).strip()
    status = str(order.get("status", "")).strip()
    expected = order.get("expected_delivery")
    delivered = order.get("delivered_on")

    if is_roman_urdu(language):
        if status == "delivered":
            text = f"Order {order_id} delivered ho gaya" + (f" on {delivered}." if delivered else ".")
        elif expected:
            text = f"Order {order_id} ka status {status} hai aur expected delivery {expected} hai."
        else:
            text = f"Order {order_id} ka status {status} hai."
    else:
        if status == "delivered":
            text = f"Order {order_id} is delivered" + (f" on {delivered}." if delivered else ".")
        elif expected:
            text = f"Order {order_id} is {status}. Expected delivery: {expected}."
        else:
            text = f"Order {order_id} is currently {status}."

    return make_response(text, language=language)


def policy_reply(topic: str, text: str, language: str = "en") -> dict[str, Any]:
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if not clean:
        return fallback(language)

    if is_roman_urdu(language):
        prefix = f"{topic} policy ye hai: "
    else:
        prefix = f"Our current {topic} policy: "
    available = MAX_REPLY_CHARS - len(prefix)
    clean = truncate_at_sentence_boundary(clean, available)
    return make_response(prefix + clean, language=language)


def cancellation_read_only_reply(
    order_id: str,
    status: str,
    eligible: bool,
    refund_days: int | None,
    cod: bool,
    language: str = "en",
) -> dict[str, Any]:
    """Stage 1 read-only cancellation answer. It never claims a write occurred."""

    if is_roman_urdu(language):
        if not eligible:
            text = f"Order {order_id} ka status {status} hai, is liye abhi cancel nahi ho sakta."
        elif cod:
            text = f"Order {order_id} cancel ke liye eligible hai. Cash on delivery mein refund nahi hota."
        elif refund_days is not None:
            text = f"Order {order_id} cancel ke liye eligible hai. Prepaid refund {refund_days} working days mein automatically hota hai."
        else:
            text = f"Order {order_id} cancel ke liye eligible hai."
    else:
        if not eligible:
            text = f"Order {order_id} is currently {status}, so it cannot be cancelled under the current policy."
        elif cod:
            text = f"Order {order_id} is eligible for cancellation. Cash-on-delivery orders have nothing to refund."
        elif refund_days is not None:
            text = f"Order {order_id} is eligible for cancellation. Prepaid refunds are automatic within {refund_days} working days."
        else:
            text = f"Order {order_id} is eligible for cancellation."

    return make_response(text, language=language)


def cancellation_clarification(order_id: str | None, language: str = "en") -> dict[str, Any]:
    if is_roman_urdu(language):
        if order_id:
            text = f"Main sirf poora order {order_id} cancel kar sakta hoon. Confirmation ke liye CONFIRM-CANCEL-{order_id} likhein."
            marker = f"CONFIRM-CANCEL-{order_id}"
        else:
            text = "Kya aap poora order cancel karna chahte hain? Order number bhejein."
            marker = ""
    else:
        if order_id:
            text = f"I can only cancel the whole order {order_id}. Reply with the exact confirmation below if that is what you want."
            marker = f"CONFIRM-CANCEL-{order_id}"
        else:
            text = "Which order would you like to cancel? Please send the order number."
            marker = ""

    markers = [marker] if marker else None
    return make_response(text, language=language, markers=markers)
