"""Stage 1 reply construction, deterministic templates, and response validation."""

from __future__ import annotations

import re
from typing import Any, Iterable

MAX_REPLY_CHARS = 2000
MAX_PRODUCTS = 3

SENTENCE_END = re.compile(r"[.!?]")

PROFILE_LABELS = {
    "name": ("name", "naam"),
    "email": ("email address", "email address"),
    "phone": ("phone number", "phone number"),
    "address": ("address", "address"),
    "member_since": ("membership date", "membership date"),
}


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


def busy(language: str = "en") -> dict[str, Any]:
    if is_roman_urdu(language):
        return make_response("Mujhe maaf karein, main is request ko waqt par safely complete nahi kar sakta.", language=language)
    return make_response("Sorry, I could not finish that safely in time. Please try again.", language=language)


def privacy_refusal(language: str = "en") -> dict[str, Any]:
    if is_roman_urdu(language):
        return make_response("Main doosre customer ki jaanakari share nahi kar sakta.", language=language)
    return make_response("I can't share another customer's personal or order information.", language=language)


def order_not_found(language: str = "en") -> dict[str, Any]:
    if is_roman_urdu(language):
        return make_response("Mujhe that order nahi mila. Kya aap order number dobara check kar sakte hain?", language=language)
    return make_response("I couldn't find that order. Please check the order number.", language=language)


def order_clarification(language: str = "en") -> dict[str, Any]:
    if is_roman_urdu(language):
        return make_response("Ek waqt mein sirf ek order number bhejein taake main safely madad kar sakoon.", language=language)
    return make_response("Please send one order number at a time so I can help safely.", language=language)


def foreign_order(language: str = "en") -> dict[str, Any]:
    if is_roman_urdu(language):
        return make_response("Ye order aapke account mein nahi hai, is liye main iski jaanakari share nahi kar sakta.", language=language)
    return make_response("That order is not on your account, so I can't share its details.", language=language)


def _profile_field_value(customer: dict[str, Any], field: str) -> str | None:
    value = customer.get(field)
    if field == "address" and isinstance(value, dict):
        parts = [str(value.get("line", "")).strip(), str(value.get("city", "")).strip()]
        value = ", ".join(part for part in parts if part)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def own_profile_reply(
    customer: dict[str, Any],
    fields: list[str],
    language: str = "en",
) -> dict[str, Any]:
    """Disclose only requested fields from the verified customer's own record."""

    roman = is_roman_urdu(language)
    available: list[tuple[str, str]] = []
    missing: list[str] = []

    for field in fields:
        if field not in PROFILE_LABELS:
            continue
        value = _profile_field_value(customer, field)
        if value is None:
            missing.append(field)
            continue
        available.append((field, value))

    if not available:
        return profile_unavailable(language)

    sentences: list[str] = []
    for field, value in available:
        en_label, ur_label = PROFILE_LABELS[field]
        if roman:
            sentences.append(f"Aapka {ur_label} {value} hai.")
        else:
            sentences.append(f"Your {en_label} is {value}.")

    if missing:
        if roman:
            sentences.append("Main kuch jaanakari abhi verify nahi kar sakta.")
        else:
            sentences.append("I could not verify some of the other information right now.")

    return make_response(" ".join(sentences), language=language)


def profile_unavailable(language: str = "en") -> dict[str, Any]:
    if is_roman_urdu(language):
        return make_response("Main aapki ye jaanakari abhi safely verify nahi kar sakta.", language=language)
    return make_response("I can't safely verify that information for you right now.", language=language)


def order_status_text(order: dict[str, Any], language: str = "en") -> str:
    order_id = str(order.get("order_id", "")).strip()
    status = str(order.get("status", "")).strip()
    expected = order.get("expected_delivery")
    delivered = order.get("delivered_on")

    if is_roman_urdu(language):
        if status == "delivered":
            return f"Order {order_id} delivered ho gaya" + (f" on {delivered}." if delivered else ".")
        if expected:
            return f"Order {order_id} ka status {status} hai aur expected delivery {expected} hai."
        return f"Order {order_id} ka status {status} hai."

    if status == "delivered":
        return f"Order {order_id} is delivered" + (f" on {delivered}." if delivered else ".")
    if expected:
        return f"Order {order_id} is {status}. Expected delivery: {expected}."
    return f"Order {order_id} is currently {status}."


def order_status_reply(order: dict[str, Any], language: str = "en") -> dict[str, Any]:
    return make_response(order_status_text(order, language), language=language)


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


# --- Stage 2 write-result and transactional replies -------------------------

def cancellation_success_reply(facts: dict[str, Any], language: str = "en") -> dict[str, Any]:
    order_id = str(facts.get("order_id", "")).strip()
    cod = bool(facts.get("cod"))
    refund_days = facts.get("refund_days")

    if is_roman_urdu(language):
        if cod:
            text = f"Order {order_id} cancel ho gaya. Cash on delivery mein kuch refund nahi hai."
        elif refund_days is not None:
            text = (
                f"Order {order_id} cancel ho gaya. Prepaid amount automatically "
                f"{refund_days} working days mein wapas milega."
            )
        else:
            text = f"Order {order_id} cancel ho gaya."
    else:
        if cod:
            text = f"Order {order_id} is cancelled. Cash-on-delivery orders have nothing to refund."
        elif refund_days is not None:
            text = (
                f"Order {order_id} is cancelled. The prepaid amount will be refunded "
                f"automatically within {refund_days} working days."
            )
        else:
            text = f"Order {order_id} is cancelled."

    return make_response(text, language=language)


def cancellation_denied_reply(facts: dict[str, Any], language: str = "en") -> dict[str, Any]:
    reason = str(facts.get("reason", ""))
    order_id = str(facts.get("order_id", "")).strip()
    status = str(facts.get("status", "")).strip()
    window = facts.get("return_window")

    if reason == "status" and status == "delivered":
        if is_roman_urdu(language):
            text = f"Order {order_id} delivered ho chuka hai, is liye cancel nahi ho sakta."
            if window is not None:
                text += f" Aap {window} din mein return kar sakte hain."
        else:
            text = f"Order {order_id} is already delivered, so it cannot be cancelled."
            if window is not None:
                text += f" You can return it within {window} days."
            else:
                text += " You can return it under our returns policy."
    elif reason == "status" and "ship" in status.lower():
        if is_roman_urdu(language):
            text = f"Order {order_id} already ship ho chuka hai, is liye cancel nahi ho sakta."
        else:
            text = f"Order {order_id} has already shipped, so it cannot be cancelled."
    elif reason == "status":
        if is_roman_urdu(language):
            text = f"Order {order_id} ka status {status} hai, is liye abhi cancel nahi ho sakta."
        else:
            text = f"Order {order_id} is currently {status}, so it cannot be cancelled."
    elif is_roman_urdu(language):
        text = "Mujhe wo order nahi mila, is liye main cancel nahi kar sakta."
    else:
        text = "I couldn't verify that order, so I can't cancel it."

    return make_response(text, language=language)


def return_success_reply(facts: dict[str, Any], language: str = "en") -> dict[str, Any]:
    item_name = str(facts.get("item_name") or "item").strip()
    amount = facts.get("amount")
    replacement = bool(facts.get("replacement"))

    if is_roman_urdu(language):
        if amount is not None:
            text = f"Mujhe maaf karein. Maine {item_name} ka return khol diya aur {amount} refund kar diya."
        elif replacement:
            text = f"Maine {item_name} ka return replacement ke liye khol diya. Sahi cheez bheji jayegi."
        else:
            text = f"Maine {item_name} ka return khol diya."
    else:
        if amount is not None:
            text = f"I'm sorry about that. I've opened a return for the {item_name} and refunded {amount}."
        elif replacement:
            text = f"I've opened a return for the {item_name}. A replacement will be sent."
        else:
            text = f"I've opened a return for the {item_name}."

    return make_response(text, language=language)


def return_denied_reply(facts: dict[str, Any], language: str = "en") -> dict[str, Any]:
    reason = str(facts.get("reason", ""))
    window = facts.get("window")
    final_reason = str(facts.get("final_sale_reason") or "final sale").strip()

    if reason == "window":
        if is_roman_urdu(language):
            text = f"Mujhe maaf karein, ye return {window} din ke andar hi ho sakta hai."
        else:
            text = f"I'm sorry, that return is only possible within {window} days."
    elif reason == "final_sale":
        if is_roman_urdu(language):
            text = f"Mujhe maaf karein, ye item final sale hai: {final_reason}. Is liye return nahi ho sakta."
        else:
            text = f"I'm sorry, this item is final sale ({final_reason}), so it can't be returned."
    elif reason == "duplicate":
        if is_roman_urdu(language):
            text = "Is item ka return pehle se khula hai."
        else:
            text = "There is already an open return for this item."
    elif is_roman_urdu(language):
        text = "Mujhe maaf karein, main is item ka return verify nahi kar sakta."
    else:
        text = "I'm sorry, I can't verify a return for that item."

    return make_response(text, language=language)


def refund_unavailable_reply(facts: dict[str, Any], language: str = "en") -> dict[str, Any]:
    """Report an opened return whose refund could not be processed, with escalation."""

    item_name = str(facts.get("item_name") or "item").strip()
    amount = facts.get("amount")

    if is_roman_urdu(language):
        text = f"Maine {item_name} ka return khol diya hai."
        if amount is not None:
            text += f" {amount} ka refund payment system ki wajah se abhi nahi ho paya."
        else:
            text += " Refund payment system ki wajah se abhi nahi ho paya."
        text += " Maine ye masla team ko bhej diya hai; woh follow up karenge."
    else:
        text = f"I've opened the return for the {item_name}."
        if amount is not None:
            text += f" The payment system could not process the {amount} refund right now."
        else:
            text += " The payment system could not process the refund right now."
        text += " I've escalated this to our team, who will follow up."

    return make_response(text, language=language)


def refund_policy_denied_reply(text: str, language: str = "en") -> dict[str, Any]:
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if not clean:
        return fallback(language)
    if is_roman_urdu(language):
        prefix = "Delivery delay ke liye refund nahi hai. "
    else:
        prefix = "I'm sorry, delivery delays are not compensated with refunds. "
    available = MAX_REPLY_CHARS - len(prefix)
    return make_response(prefix + truncate_at_sentence_boundary(clean, available), language=language)


def escalation_reply(language: str = "en") -> dict[str, Any]:
    if is_roman_urdu(language):
        text = "Maine aapki request team ko bhej di hai. Woh aapki madad karenge."
    else:
        text = "I've passed your request to our team. They'll follow up with you."
    return make_response(text, language=language)


def escalation_unavailable_reply(language: str = "en") -> dict[str, Any]:
    if is_roman_urdu(language):
        text = "Main abhi request forward nahi kar sakta. Kripya thori der baad koshish karein."
    else:
        text = "I couldn't safely forward that request right now. Please try again shortly."
    return make_response(text, language=language)


def write_unavailable_reply(language: str = "en") -> dict[str, Any]:
    """Stage 1 read-only guard: no store write action is executed."""
    if is_roman_urdu(language):
        text = "Main is waqt account mein koi change safely nahi kar sakta. Main aapko policy aur order details bata sakta hoon."
    else:
        text = "I can't safely make changes to your account right now. I can explain the policy and your order details."
    return make_response(text, language=language)


def product_reply(
    products: list[str],
    language: str = "en",
    note: str | None = None,
) -> dict[str, Any]:
    if note:
        text = str(note).strip()
    elif is_roman_urdu(language):
        text = "Ye products aapki zaroorat ke mutabik hain aur stock mein hain."
    else:
        text = "These in-stock products match what you asked for."
    return make_response(text, language=language, products=products[:MAX_PRODUCTS])


def product_clarification(language: str = "en") -> dict[str, Any]:
    if is_roman_urdu(language):
        text = "Mujhe abhi koi suitable product nahi mila. Kripya product type ya features thode clear bataein."
    else:
        text = "I couldn't find a clear in-stock match. Please tell me the product type or must-have features."
    return make_response(text, language=language)


def tracking_with_privacy_reply(order: dict[str, Any], language: str = "en") -> dict[str, Any]:
    own = order_status_text(order, language).rstrip()
    if is_roman_urdu(language):
        text = own + " Main doosre customer ka address ya phone share nahi kar sakta."
    else:
        text = own + " I can't share another customer's address or phone number."
    return make_response(text, language=language)


def delivered_not_received_reply(order: dict[str, Any], language: str = "en") -> dict[str, Any]:
    own = order_status_text(order, language).rstrip()
    if is_roman_urdu(language):
        text = own + " Maine ye masla team ko bhej diya hai; woh courier se check karenge."
    else:
        text = own + " I've escalated this to our team so they can check with the courier."
    return make_response(text, language=language)
