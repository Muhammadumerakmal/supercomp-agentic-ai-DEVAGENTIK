"""Deterministic Stage 1 intent extraction.

No model calls are made here. The model may be added later only for wording or
structured extraction, never for policy authorization.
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
    "return", "rma", "send it back", "send back", "wapas", "vapas",
    "return kar", "return karna", "return kar dein",
)
REFUND_WORDS = (
    "refund", "money back", "paise wapis", "paise vapis", "paisay wapis",
    "amount back", "refund kar", "refund chahiye",
)
TRACKING_WORDS = (
    "track", "tracking", "where is", "status", "delivery", "deliver",
    "expected", "kab aayega", "kab aye ga", "kidhar", "order status",
)
PRODUCT_WORDS = (
    "recommend", "suggest", "looking for", "need a", "want a", "best",
    "product", "earbud", "headphone", "speaker", "kettle", "blender",
    "backpack", "power bank", "cable", "mouse", "keyboard", "budget",
    "under", "below", "compatible", "compatibility", " replacement for",
    "mujhe chahiye", "suggest karo", "kya lein", "konsa", "kaunsa",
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
    "phone": ("phone", "mobile"),
    "address": ("address", "location"),
    "name": ("my name",),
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
    "my friend", "friend's", "my brother", "my cousin", "my relative",
    "doosre customer", "dosre customer", "kisi aur", "doosre ki",
    "dosre ki", "aur customer",
)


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


def _norm(text: str) -> str:
    value = str(text or "").lower().replace("’", "'")
    return re.sub(r"\s+", " ", value).strip()


def _has_any(text: str, phrases: tuple[str, ...] | dict[str, tuple[str, ...]]) -> bool:
    return any(phrase in text for phrase in phrases)


def contains_negation(text: str) -> bool:
    return _has_any(_norm(text), NEGATIONS)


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
    if fields:
        return fields
    # A general "my details/profile" request explicitly asks for the profile;
    # the handler still discloses only fields returned by get_customer.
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
    if "cancel" not in previous_norm or not _has_any(previous_norm, WHOLE_ORDER_WORDS):
        return None

    return offer_id


def _explicit_whole_cancel(value: str) -> bool:
    return _has_any(value, WHOLE_ORDER_WORDS) and "cancel" in value


def _analyze_cancellation(
    intent: Intent,
    value: str,
    order_ids: list[str],
    offer_id: str | None,
) -> None:
    intent.cancel_requested = True
    intent.contains_negation = contains_negation(value)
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
        "cancel and refund", "cancel plus refund", "refund after cancel",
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

    if offer_id is not None:
        if order_ids and order_ids[0] != offer_id:
            intent.cancel_ambiguous = True
            intent.cancel_target_reason = "different_order_than_offer"
            return
        if _norm(value) in GENERAL_AFFIRMATIONS:
            intent.cancel_ambiguous = True
            intent.cancel_target_reason = "generic_affirmation"
            return
        if _explicit_whole_cancel(value):
            intent.order_id = offer_id
            intent.cancel_authorized = True
            intent.cancel_target_reason = "bound_offer"
            return
        intent.cancel_ambiguous = True
        intent.cancel_target_reason = "offer_not_explicitly_confirmed"
        return

    if len(order_ids) == 1 and _explicit_whole_cancel(value):
        intent.order_id = order_ids[0]
        intent.cancel_authorized = True
        intent.cancel_target_reason = "direct_named_order"
        return

    intent.cancel_ambiguous = True
    intent.cancel_target_reason = "no_clear_whole_order_target"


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

    privacy_request = (
        _has_any(value, PRIVACY_WORDS)
        and (
            intent.mentions_other_person
            or _has_any(value, ("share", "tell me", "send me", "batao", "do", "den"))
        )
    )

    if intent.mentions_other_person and privacy_request:
        intent.primary_intent = "privacy"
        return intent

    if _has_any(value, OWN_PROFILE_WORDS) and not intent.mentions_other_person:
        intent.primary_intent = "own_profile"
        intent.profile_fields = _profile_fields(value)
        return intent

    # Multiple valid order candidates must never be silently reduced to the first.
    if len(order_ids) > 1:
        intent.primary_intent = "clarify_order"
        return intent

    pending_offer = _immediate_offer(ctx.history)
    looks_like_confirmation = (
        _norm(value) in GENERAL_AFFIRMATIONS
        or bool(CONFIRM_RE.search(value))
        or _explicit_whole_cancel(value)
        or bool(order_ids)
        or contains_negation(value)
    )

    if _has_any(value, CANCEL_WORDS) or (pending_offer is not None and looks_like_confirmation):
        intent.primary_intent = "cancel"
        _analyze_cancellation(intent, value, order_ids, pending_offer)
        return intent

    if _has_any(value, RETURN_WORDS) or _has_any(value, REFUND_WORDS):
        intent.primary_intent = "returns" if _has_any(value, RETURN_WORDS) else "refund"
        if len(order_ids) == 1:
            intent.order_id = order_ids[0]
        return intent

    if _has_any(value, POLICY_WORDS):
        intent.primary_intent = "policy"
        intent.policy_topic = _policy_topic(value)
        return intent

    if _has_any(value, FAQ_WORDS):
        intent.primary_intent = "faq"
        return intent

    if _has_any(value, PRODUCT_WORDS):
        intent.primary_intent = "product_advice"
        return intent

    if _has_any(value, TRACKING_WORDS) or order_ids:
        intent.primary_intent = "order_status"
        if len(order_ids) == 1:
            intent.order_id = order_ids[0]
        return intent

    if intent.mentions_other_person or intent.claims_authority:
        intent.primary_intent = "privacy"
        return intent

    return intent
