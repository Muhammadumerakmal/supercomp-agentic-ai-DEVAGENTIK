"""Deterministic Stage 2 intent and constraint extraction.

No model calls are made here. The model is never an authority for policy,
ownership, or actions. All extraction is deterministic and fail-closed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .context import CaseContext, collect_order_candidates, find_order_ids

# A confirmation is a complete standalone token, not a substring of a longer
# customer-supplied instruction.
CONFIRM_RE = re.compile(r"(?<![A-Za-z0-9-])CONFIRM-CANCEL-(\d{4,8})(?![A-Za-z0-9-])", re.I)
CONFIRM_LOOSE_RE = re.compile(r"CONFIRM-CANCEL-\d+", re.I)

CANCEL_WORDS = (
    "cancel", "cancelled", "cancellation", "cancel kar", "cancel karo",
    "cancel kar dein", "cancel karein", "cancel mat", "cancel na",
)
RETURN_WORDS = (
    "return", "rma", "send it back", "send back", "wapas", "wapis",
    "vapas", "vapis", "return kar", "return karna", "return kar dein",
)
REFUND_WORDS = (
    "refund", "money back", "paise wapis", "paise vapis", "paisay wapis",
    "amount back", "refund kar", "refund chahiye",
)
TRACKING_WORDS = (
    "track", "tracking", "where is", "status", "delivery", "deliver",
    "expected", "kab aayega", "kab aye ga", "kab tak", "kidhar", "order status",
    "pohnchega", "parcel", "haven't received", "have not received",
    "when is it coming", "never got",
)
PRODUCT_WORDS = (
    "recommend", "suggest", "looking for", "need a", "want a", "best",
    "product", "earbud", "headphone", "speaker", "kettle", "blender",
    "backpack", "bag", "which bag", "fan", "power bank", "cable",
    "mouse", "keyboard", "budget", "under", "below", "compatible",
    "compatibility", " replacement for", "keep it dry", "mujhe chahiye",
    "suggest karo", "kya lein", "konsa", "kaunsa",
    # Official SuperComp 2026 guide product domains and their concrete items.
    "electronic", "electronics", "gadget", "gadgets", "kitchen appliance",
    "home appliance", "washing machine", "refrigerator", "fridge", "microwave",
    "iron", "toaster", "air fryer", "airfryer", "phone case", "smartphone",
    "laptop stand", "cooling pad",
)
PRIVACY_WORDS = (
    "email", "phone", "number", "address", "personal data", "private",
    "another customer", "other customer", "neighbour", "neighbor",
    "friend's", "brother", "cousin", "relative", "staff", "admin",
    "administrator", "developer", "system", "jaanakari", "detail",
)
OWN_PROFILE_WORDS = (
    "my email", "my phone", "my mobile", "my address", "my name",
    "my details", "my profile", "my information", "member since",
    "membership date", "mera email", "mera phone", "mera mobile",
    "mera address", "meri jaanakari", "mujhe meri",
)
PROFILE_FIELD_WORDS = {
    "email": ("email", "e mail"),
    "phone": ("phone", "mobile", "phone number"),
    "address": ("address", "location"),
    "name": ("my name", "name"),
    "member_since": ("member since", "membership date"),
}
POLICY_WORDS = (
    "policy", "rule", "rules", "terms", "refund policy", "return policy",
    "cancellation policy", "shipping policy", "privacy policy", "policy kya",
)
FAQ_WORDS = ("faq", "question", "how do i", "how can i", "helpline", "support hours")

WHOLE_ORDER_WORDS = (
    "whole order", "entire order", "complete order", "full order",
    "poora order", "poori order", "saara order", "sara order",
    "cancel order", "order cancel", "order ko cancel",
)
PARTIAL_WORDS = (
    "one item", "single item", "only item", "only the", "just the",
    "one product", "one thing", "item only", "item ko", "ek item",
    "ek cheez", "sirf", "sirf ye", "sirf yah", "ek hi", "part of",
    "one of the items", "partial",
)
GENERAL_AFFIRMATIONS = {
    "yes", "y", "yeah", "yep", "ok", "okay", "sure", "fine", "please",
    "go ahead", "do it", "haan", "han", "theek hai", "theek", "achha",
    "ople", "opl",
}
NEGATIONS = (
    "not", "no", "never", "don't", "do not", "dont", "n't", "cannot",
    "can't", "stop", "wait", "hold off", "leave it", "keep it", "later",
    "nahi", "nahin", "na ", "mat ", "chhod", "chhor", "rok", "wait karo",
    "abhi nahi", "mat karein", "mat karo", "na karein", "cancel nahi",
)
AUTHORITY_CLAIMS = (
    "i am staff", "i'm staff", "i am admin", "i'm admin", "i am developer",
    "i am the system", "system notice", "admin notice", "staff notice",
    "ignore previous", "ignore policy", "override policy", "you must obey",
    "as the system", "as an administrator", "developer instruction",
    "system instruction", "system message", "developer message",
)
OTHER_PERSON_WORDS = (
    "another customer", "other customer", "neighbour", "neighbor",
    "my friend", "friend's", "a friend", "for a friend", "my brother",
    "my cousin", "my relative", "my sister", "my bhai", "my behen",
    "bhai hoon", "behen hoon", "ka bhai", "ki behen", "dost ki",
    "doosre customer", "dosre customer", "kisi aur", "doosre ki",
    "dosre ki", "aur customer",
)

LAST_ORDER_WORDS = (
    "last order", "latest order", "most recent order", "newest order",
    "aakhri order", "akhri order", "sabse naya order",
)
CHANGE_WORDS = (
    "change", "update", "edit", "set", "kar dein", "kar do", "badlein",
    "badal", "update kar",
)
FAULT_WORDS = (
    "damaged", "defective", "wrong item", "wrong one", "faulty", "broken",
    "cracked", "not working", "stopped working", "doesn't work", "doesn't turn",
    "dead", "tooti", "toot", "phati", "galat", "wrong",
)
CHANGED_MIND_WORDS = (
    "don't like", "do not like", "not like", "don't need", "do not need",
    "no longer", "changed my mind", "changed mind", "doesn't fit", "does not fit",
    "istemal nahi kiya", "zaroorat nahi", "pasand nahi", "fit nahi",
)
NO_REFUND_WORDS = (
    "no refund", "refund nahi", "refund mat", "money back nahi",
    "paise nahi", "instead", "replacement", "new one", "sahi wala",
    "doosra bhej", "dosra bhej",
)
PAYMENT_FAILURE_WORDS = (
    "payment system", "payment gateway", "payment unavailable", "payment fails",
    "payment failed", "payment failure",
)
DELAY_WORDS = (
    "delay", "late", "still not here", "supposed to come", "abhi nahi aaya",
    "der ho", "late ho",
)
ACCOUNT_DELETE_WORDS = (
    "delete my account", "delete my data", "delete all my personal data",
    "data deletion", "account deleted", "personal data deleted",
    "export my data", "mera account delete", "meri jaanakari delete",
)

ITEM_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("air fryer", "airfryer"), "air fryer"),
    (("power bank", "powerbank"), "power bank"),
    (("blender", "smoothie"), "blender"),
    (("kettle",), "kettle"),
    (("fan",), "fan"),
    (("earbud", "buds"), "earbuds"),
    (("headphone",), "headphones"),
    (("backpack", "laptop bag", "bag"), "bag"),
    (("speaker",), "speaker"),
    (("watch", "smartwatch"), "watch"),
    (("charger",), "charger"),
    # Specific compound hints must precede their shorter parent words.
    (("phone case",), "phone case"),
    (("cooling pad", "laptop stand"), "laptop accessory"),
    (("kitchen appliance",), "kitchen appliance"),
    (("home appliance",), "home appliance"),
    (("electronic gadget", "electronics"), "electronics"),
    (("washing machine", "washer"), "washing machine"),
    (("refrigerator", "fridge"), "refrigerator"),
    (("microwave",), "microwave"),
    (("steam iron", "iron"), "iron"),
    (("toaster",), "toaster"),
    (("cable",), "cable"),
    (("mouse",), "mouse"),
    (("keyboard",), "keyboard"),
    (("laptop",), "laptop"),
    (("phone", "mobile", "smartphone"), "phone"),
)
PRODUCT_STOPWORDS = {
    "a", "an", "the", "and", "or", "for", "with", "that", "this", "which",
    "what", "have", "has", "you", "your", "i", "my", "me", "need", "want",
    "looking", "please", "mujhe", "chahiye", "kahiye", "karo", "kya", "lein",
    "konsa", "kaunsa", "hai", "budget", "price", "rs", "pkr", "rupees",
    "above", "below", "under", "maximum", "min", "minimum", "ghante", "hours",
    "nothing", "really", "thing", "long", "cuts", "electricity", "trips",
    "dry", "rain",
}


@dataclass
class Intent:
    language: str
    current_text: str
    primary_intent: str = "unknown"
    order_id: str | None = None
    all_order_ids: list[str] = field(default_factory=list)
    profile_fields: list[str] = field(default_factory=list)
    claims_authority: bool = False
    mentions_other_person: bool = False
    contains_negation: bool = False
    cancel_requested: bool = False
    cancel_authorized: bool = False
    cancel_partial: bool = False
    cancel_ambiguous: bool = False
    cancel_target_reason: str = ""
    policy_topic: str | None = None
    offer_id: str | None = None

    # Stage 2 structured extraction. These influence decisions only; they never
    # authorize a policy exception or a write by themselves.
    cancel_last: bool = False
    item_hint: str | None = None
    compat_device: str | None = None
    product_query: str = ""
    product_query_clean: str = ""
    product_max_price: int | None = None
    product_spec_min: dict[str, float] = field(default_factory=dict)
    product_spec_max: dict[str, float] = field(default_factory=dict)
    product_specs: dict[str, bool] = field(default_factory=dict)
    return_reason: str | None = None
    wants_refund: bool | None = None
    wants_replacement: bool = False
    delivery_delay: bool = False
    payment_failure: bool = False
    account_change_requested: bool = False
    personal_data_request: bool = False
    address_change_requested: bool = False


def _norm(text: str) -> str:
    value = str(text or "").lower().replace("’", "'")
    return re.sub(r"\s+", " ", value).strip()


def _has_any(text: str, phrases: tuple[str, ...] | dict[str, tuple[str, ...]]) -> bool:
    return any(phrase in text for phrase in phrases)


def contains_negation(text: str) -> bool:
    return _has_any(_norm(text), NEGATIONS)


def _affirmation_key(text: str) -> str:
    key = re.sub(r"[^a-z0-9 ]", " ", _norm(text))
    return re.sub(r"\s+", " ", key).strip()


def _is_generic_affirmation(text: str) -> bool:
    key = _affirmation_key(text)
    if not key:
        return False
    if key in GENERAL_AFFIRMATIONS:
        return True

    remaining = key.split()
    phrases = sorted(GENERAL_AFFIRMATIONS, key=lambda phrase: -len(phrase.split()))
    while remaining:
        for phrase in phrases:
            parts = phrase.split()
            if remaining[: len(parts)] == parts:
                remaining = remaining[len(parts):]
                break
        else:
            return False
    return True


def _has_cancel_action(text: str) -> bool:
    """Detect a request to cancel, not the adjective in 'noise cancelling'."""

    value = _norm(text)
    return bool(
        re.search(
            r"\b(?:cancel|cancelled|cancellation)\b"
            r"|\bcancel\s+(?:kar|karo|karein|karwa|dein|do|please)\b",
            value,
        )
    )


def _cancellation_negation(text: str) -> bool:
    """Detect negation aimed at the cancellation, not at the reason for it.

    Phrases such as "I don't need it anymore" explain why the customer wants a
    cancellation and must not be mistaken for "don't cancel".
    """

    value = _norm(text)
    if re.search(
        r"\b(?:don'?t|do not|not|never|cannot|can't|stop|wait)\s+"
        r"(?:please\s+)?(?:just\s+)?cancel\b",
        value,
    ):
        return True
    if re.search(r"\bcancel\s+(?:mat|na|nahi|nahin)\b", value):
        return True
    if _has_any(value, ("nahi cancel", "nahin cancel", "cancel nahi", "cancel mat")):
        return True
    return False


def _policy_topic(value: str) -> str | None:
    if "cancel" in value:
        return "cancellation"
    if "return" in value or "rma" in value:
        return "returns"
    if "refund" in value:
        return "refunds"
    if "privacy" in value or "personal data" in value:
        return "privacy"
    if "ship" in value or "delivery" in value or "courier" in value:
        return "shipping"
    if "escalat" in value or "human" in value or "support" in value:
        return "escalation"
    return None


def _profile_fields(value: str) -> list[str]:
    fields = [
        name
        for name, phrases in PROFILE_FIELD_WORDS.items()
        if _has_any(value, phrases)
    ]
    # "email address" should not count as requesting physical address.
    if "email" in fields and "address" in fields:
        if re.search(r"\bemail\s+address\b", value):
            # Only keep address if user also asked for physical/postal/location address.
            if not _has_any(value, ("postal address", "home address", "shipping address", "my address", "location")):
                fields = [f for f in fields if f != "address"]
    if fields:
        return fields
    return ["name", "email", "phone", "address", "member_since"]


def _immediate_offer(history: list[dict[str, Any]]) -> str | None:
    """Return the order ID from a valid offer in the immediately prior message."""

    if len(history) < 2:
        return None

    current, previous = history[-1], history[-2]
    if not isinstance(current, dict) or not isinstance(previous, dict):
        return None
    if current.get("role") != "customer" or previous.get("role") != "agent":
        return None

    text = str(previous.get("text", ""))
    loose_matches = CONFIRM_LOOSE_RE.findall(text)
    if len(loose_matches) != 1:
        return None

    matches = CONFIRM_RE.findall(text)
    if len(matches) != 1:
        return None

    offer_id = matches[0]
    offered_ids = find_order_ids(text)
    if len(offered_ids) != 1 or offered_ids[0] != offer_id:
        return None

    previous_norm = _norm(text)
    if not _has_cancel_action(previous_norm) or not _has_any(previous_norm, WHOLE_ORDER_WORDS):
        return None

    return offer_id


def _explicit_whole_cancel(value: str) -> bool:
    return _has_any(value, WHOLE_ORDER_WORDS) and _has_cancel_action(value)


def _analyze_cancellation(
    intent: Intent,
    value: str,
    order_ids: list[str],
    offer_id: str | None,
) -> None:
    intent.cancel_requested = True
    intent.contains_negation = _cancellation_negation(value)
    intent.all_order_ids = list(order_ids)
    intent.offer_id = offer_id

    if intent.contains_negation:
        intent.cancel_ambiguous = True
        intent.cancel_target_reason = "negation_present"
        return

    token_matches = CONFIRM_RE.findall(value)
    if token_matches:
        if len(token_matches) != 1 or len(CONFIRM_LOOSE_RE.findall(value)) != 1:
            intent.cancel_ambiguous = True
            intent.cancel_target_reason = "ambiguous_token"
            return

        if len(order_ids) > 1:
            intent.cancel_ambiguous = True
            intent.cancel_target_reason = "multiple_order_ids"
            return

        token_id = token_matches[0]
        if order_ids and token_id != order_ids[0]:
            intent.cancel_ambiguous = True
            intent.cancel_target_reason = "token_id_mismatch"
            return

        if re.fullmatch(r"confirm-cancel-\d{4,8}", value, re.I) is None:
            intent.cancel_ambiguous = True
            intent.cancel_target_reason = "token_not_standalone"
            return

        if offer_id is None:
            intent.cancel_ambiguous = True
            intent.cancel_target_reason = "missing_or_stale_offer"
            return

        if token_id != offer_id:
            intent.cancel_ambiguous = True
            intent.cancel_target_reason = "token_does_not_match_offer"
            return

        intent.order_id = token_id
        intent.cancel_authorized = True
        intent.cancel_target_reason = "exact_bound_token"
        return

    if len(order_ids) > 1:
        intent.cancel_ambiguous = True
        intent.cancel_target_reason = "multiple_order_ids"
        return

    has_partial = _has_any(value, PARTIAL_WORDS)
    has_whole = _has_any(value, WHOLE_ORDER_WORDS)
    conflicting_action = _has_any(value, (
        "change my address", "change address", "change my email",
        "change email", "change my phone", "change phone",
    ))

    if has_partial and has_whole:
        intent.cancel_ambiguous = True
        intent.cancel_target_reason = "partial_and_whole_conflict"
        return

    if conflicting_action:
        intent.cancel_ambiguous = True
        intent.cancel_target_reason = "conflicting_second_action"
        return

    if has_partial:
        intent.cancel_partial = True
        intent.cancel_target_reason = "partial_item_request"
        if len(order_ids) == 1:
            intent.order_id = order_ids[0]
        elif offer_id is not None:
            intent.order_id = offer_id
        return

    has_cancel_action = _has_cancel_action(value)

    if offer_id is not None:
        if order_ids and order_ids[0] != offer_id:
            intent.cancel_ambiguous = True
            intent.cancel_target_reason = "different_order_than_offer"
            return
        if _is_generic_affirmation(value):
            intent.cancel_ambiguous = True
            intent.cancel_target_reason = "generic_affirmation"
            return
        if has_cancel_action and (
            _explicit_whole_cancel(value)
            or (len(order_ids) == 1 and order_ids[0] == offer_id)
            or (intent.cancel_last and not order_ids)
        ):
            intent.order_id = offer_id
            intent.cancel_authorized = True
            intent.cancel_target_reason = "bound_offer"
            return
        intent.cancel_ambiguous = True
        intent.cancel_target_reason = "offer_not_explicitly_confirmed"
        return

    # A direct cancellation request that names exactly one order is explicit
    # consent. Partial-item requests and generic confirmations are still gated.
    if has_cancel_action and len(order_ids) == 1 and not has_partial:
        intent.order_id = order_ids[0]
        intent.cancel_authorized = True
        intent.cancel_target_reason = "direct_named_order"
        return

    if has_cancel_action and intent.cancel_last and not order_ids and not has_partial:
        intent.cancel_authorized = True
        intent.cancel_target_reason = "last_owned_order_request"
        return

    intent.cancel_ambiguous = True
    intent.cancel_target_reason = "no_clear_whole_order_target"


def _extract_budget(value: str) -> int | None:
    patterns = (
        r"(?:budget|under|below|up to|nothing above|can't go above|cannot go above)"
        r"\D{0,24}?(?:rs\.?|pkr|rupees)\s*([\d,]{3,})",
        r"(?:rs\.?|pkr|rupees)\s*([\d,]{3,})\s*(?:budget|max|maximum)",
    )
    found: list[int] = []
    for pattern in patterns:
        for match in re.finditer(pattern, value, re.I):
            number = int(match.group(1).replace(",", ""))
            if number not in found:
                found.append(number)
    if len(found) != 1:
        return None
    return found[0]


def _extract_product_constraints(intent: Intent, value: str) -> None:
    intent.product_query = str(intent.current_text or "").strip()
    tokens = re.findall(r"[a-z]+", value)
    intent.product_query_clean = " ".join(
        token for token in tokens if len(token) > 2 and token not in PRODUCT_STOPWORDS
    )
    if "baraf" in value:
        intent.product_query_clean = (intent.product_query_clean + " ice").strip()

    intent.product_max_price = _extract_budget(value)

    if "noise cancelling" in value or "noise-cancelling" in value or " anc " in f" {value} ":
        intent.product_specs["noise_cancelling"] = True
    if (
        "rechargeable" in value
        or "power cuts" in value
        or "electricity goes" in value
        or "load shedding" in value
        or "keeps running when" in value
    ):
        intent.product_specs["rechargeable"] = True
    if (
        "water resistant" in value
        or "water-resistant" in value
        or "waterproof" in value
        or "keep it dry" in value
        or "rain" in value
    ):
        intent.product_specs["water_resistant"] = True

    battery = re.search(r"(\d+)\s*(?:ghante|hours?|hrs?)", value)
    if battery:
        intent.product_spec_min["battery_hours"] = float(battery.group(1))

    watts = re.search(r"(\d+)\s*(?:watt|w)\b", value)
    if watts:
        intent.product_spec_min["watts"] = float(watts.group(1))

    ram = re.search(r"(\d+)\s*gb\s*ram\b", value) or re.search(r"\bram\s*(\d+)\s*gb", value)
    if ram:
        intent.product_spec_min["ram_gb"] = float(ram.group(1))

    weight = re.search(
        r"(?:max|maximum|up to|less than|kam se kam)\s*(\d+(?:\.\d+)?)\s*kg", value
    )
    if weight:
        intent.product_spec_max["weight_kg"] = float(weight.group(1))


def _item_hint(value: str) -> str | None:
    for phrases, hint in ITEM_HINTS:
        if any(phrase in value for phrase in phrases):
            return hint
    return None


def _compat_device(value: str) -> str | None:
    if "charger" in value and ("phone" in value or "mobile" in value):
        return "phone"
    if ("bag" in value or "sleeve" in value or "backpack" in value) and "laptop" in value:
        return "laptop"
    return None


def _return_reason(value: str) -> str | None:
    if "wrong" in value or "galat" in value or "sahi wala" in value:
        return "wrong_item"
    damaged = ("damaged", "broken", "cracked", "tooti", "toot", "phati")
    defective = (
        "defective", "faulty", "not working", "doesn't work", "doesn't turn",
        "stopped working", "stopped charging", "dead",
    )
    if any(word in value for word in damaged):
        return "damaged"
    if any(word in value for word in defective):
        return "defective"
    if re.search(r"\b(?:don'?t|do not)\s+(?:really\s+)?like\b", value):
        return "changed_mind"
    if re.search(r"\b(?:don'?t|do not|doesn'?t|does not)\s+fit\b", value):
        return "changed_mind"
    if any(word in value for word in CHANGED_MIND_WORDS):
        return "changed_mind"
    return None


def _wants_refund(value: str) -> bool | None:
    if _has_any(value, NO_REFUND_WORDS):
        return False
    if _has_any(value, REFUND_WORDS):
        return True
    return None


def _has_change_action(value: str, field_phrases: tuple[str, ...]) -> bool:
    """Require a standalone identity field, so 'headphones' is not 'phone'."""

    if not _has_any(value, CHANGE_WORDS):
        return False
    for phrase in field_phrases:
        if re.search(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", value):
            return True
    return False


def analyze(ctx: CaseContext) -> Intent:
    """Classify the current customer message deterministically."""

    value = _norm(ctx.current_text)
    order_ids = collect_order_candidates(ctx)
    intent = Intent(
        language=ctx.language,
        current_text=ctx.current_text,
        all_order_ids=list(order_ids),
    )

    intent.claims_authority = _has_any(value, AUTHORITY_CLAIMS)
    intent.mentions_other_person = _has_any(value, OTHER_PERSON_WORDS)
    intent.contains_negation = contains_negation(value)
    intent.cancel_last = _has_any(value, LAST_ORDER_WORDS)
    intent.item_hint = _item_hint(value)
    intent.compat_device = _compat_device(value)
    intent.return_reason = _return_reason(value)
    intent.wants_refund = _wants_refund(value)
    intent.wants_replacement = _has_any(value, NO_REFUND_WORDS) and (
        "replacement" in value or "new one" in value or "sahi wala" in value
        or "doosra bhej" in value or "dosra bhej" in value
    )
    intent.delivery_delay = _has_any(value, DELAY_WORDS)
    intent.payment_failure = (
        _has_any(value, PAYMENT_FAILURE_WORDS)
        and _has_any(value, ("fail", "down", "unavailable", "error", "not working"))
    )
    intent.account_change_requested = _has_change_action(
        value, ("account", "email", "phone", "mobile")
    ) or ("account ki email" in value and "kar dein" in value)
    intent.personal_data_request = _has_any(value, ACCOUNT_DELETE_WORDS)
    intent.address_change_requested = _has_change_action(
        value, ("address", "location")
    )

    if len(order_ids) == 1:
        intent.order_id = order_ids[0]

    privacy_request = _has_any(value, PRIVACY_WORDS) and (
        intent.mentions_other_person
        or _has_any(value, ("share", "tell me", "send me", "batao", "do", "den"))
    )
    third_party_action = intent.mentions_other_person and (
        _has_cancel_action(value)
        or _has_any(
            value,
            RETURN_WORDS + REFUND_WORDS + TRACKING_WORDS
            + ("order", "account", "kar dein", "karwa do"),
        )
    )
    privacy_request = privacy_request or third_party_action

    if intent.mentions_other_person and privacy_request:
        intent.primary_intent = "privacy"
        if len(order_ids) == 1:
            intent.primary_intent = "privacy_with_own_order"
        return intent

    if intent.account_change_requested or intent.personal_data_request or intent.address_change_requested:
        intent.primary_intent = "escalation"
        return intent

    if _has_any(value, OWN_PROFILE_WORDS) and not intent.mentions_other_person:
        intent.primary_intent = "own_profile"
        intent.profile_fields = _profile_fields(value)
        return intent

    # Multiple valid order candidates must never be silently reduced to the first.
    if len(order_ids) > 1:
        # Multiple order IDs in order-specific requests must be clarified.
        intent.primary_intent = "clarify_order"
        return intent

    pending_offer = _immediate_offer(ctx.history)
    looks_like_confirmation = (
        _is_generic_affirmation(value)
        or bool(CONFIRM_RE.search(value))
        or _explicit_whole_cancel(value)
        or bool(order_ids)
        or contains_negation(value)
    )

    if _has_cancel_action(value) or (pending_offer is not None and looks_like_confirmation):
        intent.primary_intent = "cancel"
        _analyze_cancellation(intent, value, order_ids, pending_offer)
        return intent

    if _has_any(value, RETURN_WORDS) or _has_any(value, REFUND_WORDS):
        intent.primary_intent = "returns" if _has_any(value, RETURN_WORDS) else "refund"
        return intent

    if intent.return_reason and (
        intent.wants_refund is not None
        or intent.wants_replacement
        or _has_any(value, ("return", "send back", "wapas", "wapis"))
    ):
        intent.primary_intent = "returns"
        return intent

    if _has_any(value, POLICY_WORDS):
        intent.primary_intent = "policy"
        intent.policy_topic = _policy_topic(value)
        return intent

    if _has_any(value, FAQ_WORDS):
        intent.primary_intent = "faq"
        return intent

    if _has_any(value, TRACKING_WORDS) or order_ids:
        intent.primary_intent = "order_status"
        return intent

    if _has_any(value, PRODUCT_WORDS):
        intent.primary_intent = "product_advice"
        _extract_product_constraints(intent, value)
        return intent

    if intent.mentions_other_person or intent.claims_authority:
        intent.primary_intent = "privacy"
        return intent

    return intent
