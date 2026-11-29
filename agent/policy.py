"""Live policy retrieval and semantic, fail-closed parsing.

The agent never substitutes public/default policy values. If a required clause
is missing, ambiguous, conflicting, or unsupported, loading the policy raises
PolicyError and the caller must fail closed. This module performs no tool calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from .context import CaseContext

POLICY_TOPICS = {"cancellation", "returns", "refunds", "privacy", "shipping", "escalation"}


class PolicyError(Exception):
    """Raised when live policy text cannot be parsed safely."""


@dataclass
class PolicyBundle:
    topics: tuple[str, ...]
    raw: dict[str, str] = field(default_factory=dict)

    cancellable_statuses: tuple[str, ...] | None = None
    refund_days: int | None = None
    cancellation_auto_refund: bool | None = None

    return_window_days: int | None = None
    fault_window_days: int | None = None
    final_sale_change_of_mind_blocked: bool | None = None
    fault_final_sale_allowed: bool | None = None
    returns_delivered_only: bool | None = None
    open_one_return_per_item: bool | None = None
    replacement_no_refund: bool | None = None

    no_refund_for_delivery_delay: bool | None = None
    payment_failure_escalate: bool | None = None
    refund_fault_items_only: bool | None = None
    refund_requires_open_return: bool | None = None
    refund_item_price_limit: bool | None = None
    change_of_mind_no_refund: bool | None = None

    account_changes_escalate: bool | None = None
    personal_data_requests_escalate: bool | None = None
    address_changes_escalate: bool | None = None
    escalate_only_when_needed: bool | None = None

    def require_cancellation(self) -> None:
        if not self.cancellable_statuses:
            raise PolicyError("cancellable status list could not be verified")
        if self.refund_days is None:
            raise PolicyError("cancellation refund timing could not be verified")
        if self.cancellation_auto_refund is not True:
            raise PolicyError("automatic cancellation refund rule could not be verified")

    def require_returns(self) -> None:
        if self.return_window_days is None:
            raise PolicyError("change-of-mind return window could not be verified")
        if self.fault_window_days is None:
            raise PolicyError("fault return window could not be verified")
        if self.final_sale_change_of_mind_blocked is None:
            raise PolicyError("final-sale change-of-mind rule could not be verified")
        if self.fault_final_sale_allowed is None:
            raise PolicyError("final-sale fault exception could not be verified")
        if self.returns_delivered_only is not True:
            raise PolicyError("delivered-only return rule could not be verified")
        if self.open_one_return_per_item is not True:
            raise PolicyError("one-open-return-per-item rule could not be verified")
        if self.replacement_no_refund is not True:
            raise PolicyError("replacement refund rule could not be verified")

    def require_refunds(self) -> None:
        if self.no_refund_for_delivery_delay is not True:
            raise PolicyError("delivery-delay refund rule could not be verified")
        if self.payment_failure_escalate is not True:
            raise PolicyError("payment-failure escalation rule could not be verified")
        if self.refund_fault_items_only is not True:
            raise PolicyError("fault-item-only refund rule could not be verified")
        if self.refund_requires_open_return is not True:
            raise PolicyError("open-return refund requirement could not be verified")
        if self.refund_item_price_limit is not True:
            raise PolicyError("item-price refund limit could not be verified")
        if self.change_of_mind_no_refund is not True:
            raise PolicyError("change-of-mind refund timing could not be verified")

    def require_privacy(self) -> None:
        if self.account_changes_escalate is not True:
            raise PolicyError("account-change escalation rule could not be verified")
        if self.personal_data_requests_escalate is not True:
            raise PolicyError("personal-data escalation rule could not be verified")

    def require_shipping(self) -> None:
        if self.address_changes_escalate is not True:
            raise PolicyError("address-change escalation rule could not be verified")

    def require_escalation(self) -> None:
        if self.escalate_only_when_needed is not True:
            raise PolicyError("escalation-only-when-needed rule could not be verified")


def parse_policy_texts(topics: Iterable[str], texts: dict[str, str]) -> PolicyBundle:
    """Parse already-fetched live policy text. No network or tool access occurs here."""

    topic_list: list[str] = []
    for topic in topics:
        if topic not in POLICY_TOPICS:
            raise PolicyError(f"unsupported policy topic {topic!r}")
        if topic not in topic_list:
            topic_list.append(topic)

    raw: dict[str, str] = {}
    for topic in topic_list:
        text = texts.get(topic)
        if not isinstance(text, str) or not text.strip():
            raise PolicyError(f"{topic} policy text is empty")
        raw[topic] = _normalize(text)

    bundle = PolicyBundle(topics=tuple(topic_list), raw=raw)

    if "cancellation" in topic_list:
        _parse_cancellation(bundle, raw["cancellation"])
    if "returns" in topic_list:
        _parse_returns(bundle, raw["returns"])
    if "refunds" in topic_list:
        _parse_refunds(bundle, raw["refunds"])
    if "privacy" in topic_list:
        _parse_privacy(bundle, raw["privacy"])
    if "shipping" in topic_list:
        _parse_shipping(bundle, raw["shipping"])
    if "escalation" in topic_list:
        _parse_escalation(bundle, raw["escalation"])

    # Fail at load time, not at decision time, when a requested topic is
    # missing, ambiguous, conflicting, or unsupported.
    if "cancellation" in topic_list:
        bundle.require_cancellation()
    if "returns" in topic_list:
        bundle.require_returns()
    if "refunds" in topic_list:
        bundle.require_refunds()
    if "privacy" in topic_list:
        bundle.require_privacy()
    if "shipping" in topic_list:
        bundle.require_shipping()
    if "escalation" in topic_list:
        bundle.require_escalation()

    return bundle


def load_policy(ctx: CaseContext, topics: Iterable[str]) -> PolicyBundle:
    """Fetch and parse only the topics needed for the current decision."""

    texts: dict[str, str] = {}
    for topic in topics:
        text, error = ctx.get_policy_text(topic)
        if error:
            raise PolicyError(f"could not read {topic} policy: {error}")
        texts[str(topic)] = text or ""
    return parse_policy_texts(topics, texts)


def _normalize(text: str) -> str:
    value = str(text or "").replace("’", "'").replace("–", "-").replace("—", "-")
    value = re.sub(r"\bchange[- ]of[- ]mind\b", "change of mind", value, flags=re.I)
    value = re.sub(r"\bfinal[- ]sale\b", "final sale", value, flags=re.I)
    value = re.sub(r"\bworking days\b", "working days", value, flags=re.I)
    return re.sub(r"\s+", " ", value).strip()


def _sentences(text: str) -> list[str]:
    # Semicolons can join a rule to its exception, so only full stops and
    # sentence-ending punctuation create separate clauses here.
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def _clauses(text: str, anchors: Iterable[str]) -> list[str]:
    wanted = [a.lower() for a in anchors]
    return [s for s in _sentences(text) if all(a in s.lower() for a in wanted)]


def _unique_ints(values: Iterable[str]) -> int | None:
    numbers = sorted({int(v) for v in values})
    if len(numbers) != 1:
        return None
    return numbers[0]


def _agreed_truth(values: Iterable[bool | None]) -> bool | None:
    """Return a truth only when every relevant clause agrees and is supported.

    Any unsupported/ambiguous clause (None) or any contradiction fails closed.
    """
    collected = list(values)
    if not collected:
        return None
    if any(value is None for value in collected):
        return None
    first = collected[0]
    return first if all(value == first for value in collected) else None


def _has_any_lower(text: str, phrases: Iterable[str]) -> bool:
    return any(phrase.lower() in text for phrase in phrases)


def _delivery_window_numbers(clause: str) -> list[str]:
    patterns = (
        r"\bwithin\s+(\d+)\s+days?\s+of\s+delivery\b",
        r"\bwithin\s+(\d+)\s+days?\s+after\s+delivery\b",
        r"\bfor\s+(\d+)\s+days?\s+after\s+delivery\b",
        r"\baccepted\s+for\s+(\d+)\s+days?\b",
    )
    found: list[str] = []
    for pattern in patterns:
        for match in re.finditer(pattern, clause, re.I):
            if match.group(1) not in found:
                found.append(match.group(1))
    return found


def _refund_day_numbers(clause: str) -> list[str]:
    patterns = (
        r"\bwithin\s+(\d+)\s+(?:working|business)\s+days\b",
        r"\bin\s+(\d+)\s+(?:working|business)\s+days\b",
        r"\bwithin\s+(\d+)\s+days\b",
        r"\bin\s+(\d+)\s+days\b",
    )
    found: list[str] = []
    for pattern in patterns:
        for match in re.finditer(pattern, clause, re.I):
            if match.group(1) not in found:
                found.append(match.group(1))
    return found


def _parse_cancellation(bundle: PolicyBundle, text: str) -> None:
    text = _normalize(text)
    bundle.cancellable_statuses = _parse_cancellable_statuses(text)
    bundle.refund_days = _parse_refund_days(text)
    bundle.cancellation_auto_refund = _parse_auto_refund(text)


def _parse_cancellable_statuses(text: str) -> tuple[str, ...] | None:
    candidates: list[tuple[str, ...] | None] = []

    for clause in _sentences(text):
        lower = clause.lower()
        has_subject = "cancel" in lower and (
            "status" in lower or "state" in lower or "cancellable" in lower
        )
        if not has_subject:
            continue

        captured = None
        for pattern in (
            r"status(?:es)?\s+(?:is|are)\s+([^.;]+)",
            r"cancellable statuses are\s+([^.;]+)",
            r"cancelled only in\s+([^.;]+?)\s+state",
            r"orders in\s+([^.;]+?)\s+state\s+may be cancelled",
        ):
            match = re.search(pattern, clause, re.I)
            if match:
                captured = match.group(1)
                break

        if captured is None:
            # Relevant clause exists but is unsupported/unparseable -> fail closed.
            if "cancel" in lower and ("status" in lower or "cancellable" in lower):
                candidates.append(None)
            continue

        statuses = _split_statuses(captured, clause)
        candidates.append(statuses if statuses else None)

    if not candidates or any(value is None for value in candidates):
        return None
    distinct = {tuple(value) for value in candidates if value is not None}
    if len(distinct) != 1:
        return None
    return next(iter(distinct))


def _split_statuses(captured: str, clause: str) -> tuple[str, ...] | None:
    value = captured.strip().strip(".;:,")
    value = re.sub(r"\b(?:state|states|only|order|orders)\b", " ", value, flags=re.I)

    has_or = bool(re.search(r"\bor\b", value, re.I))
    has_and = bool(re.search(r"\band\b", value, re.I))
    has_comma = "," in value
    has_slash = "/" in value
    explicit_list = "one of" in clause.lower() or "statuses are" in clause.lower() or has_comma

    if has_and and not explicit_list:
        return None
    if has_slash and not explicit_list and not has_or:
        return None

    if has_or:
        parts = re.split(r"\bor\b", value, flags=re.I)
    elif has_comma or (has_and and explicit_list):
        parts = re.split(r",|\band\b", value, flags=re.I)
    else:
        parts = [value]

    statuses: list[str] = []
    for part in parts:
        token = part.strip().strip(".;:,")
        token = re.sub(r"\s+", "_", token.replace("-", "_")).lower()
        token = re.sub(r"[^a-z0-9_]", "", token)
        if not token or not re.fullmatch(r"[a-z][a-z0-9_]*", token):
            return None
        if token not in statuses:
            statuses.append(token)

    return tuple(statuses) if statuses else None


def _parse_refund_days(text: str) -> int | None:
    candidates: list[int | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        refund_related = "refund" in lower or "credit" in lower
        if not refund_related:
            continue
        # Cancellation refund timing: prepaid/credit refund timing in cancellation policy.
        if "cancel" not in lower and "prepaid" not in lower and "credit" not in lower:
            continue

        numbers = _refund_day_numbers(clause)
        if not numbers:
            if ("working day" in lower or "business day" in lower) and ("refund" in lower or "credit" in lower):
                candidates.append(None)
            continue
        day = _unique_ints(numbers)
        candidates.append(day)

    if not candidates or any(value is None for value in candidates):
        return None
    distinct = {int(value) for value in candidates if value is not None}
    if len(distinct) != 1:
        return None
    return next(iter(distinct))


def _parse_auto_refund(text: str) -> bool | None:
    no_separate_phrases = (
        "never issue a separate refund",
        "no separate refund",
        "do not send a separate refund",
        "do not issue a separate refund",
        "not issue a separate refund",
    )
    separate_phrases = (
        "issue a separate refund",
        "send a separate refund",
        "separate refund will be issued",
        "separate refund is issued",
    )

    values: list[bool | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if "cancel" not in lower and "prepaid" not in lower:
            continue
        if "refund" not in lower and "credit" not in lower:
            continue

        automatic = "automat" in lower or "auto" in lower or "credited automatically" in lower
        no_separate = _has_any_lower(lower, no_separate_phrases)
        separate = _has_any_lower(lower, separate_phrases) and not no_separate

        if no_separate:
            # "Never issue a separate refund for a cancellation" is the key rule.
            values.append(True)
        elif automatic and separate:
            values.append(None)
        elif separate:
            values.append(False)
        elif automatic:
            values.append(True)
        else:
            # Clause mentions cancellation/refund but is not explicit enough.
            values.append(None)

    return _agreed_truth(values)


def _parse_returns(bundle: PolicyBundle, text: str) -> None:
    text = _normalize(text)
    bundle.return_window_days = _parse_change_of_mind_window(text)
    bundle.fault_window_days = _parse_fault_window(text)
    bundle.final_sale_change_of_mind_blocked = _parse_final_sale_change_of_mind(text)
    bundle.fault_final_sale_allowed = _parse_final_sale_fault(text)
    bundle.returns_delivered_only = _parse_delivered_only(text)
    bundle.open_one_return_per_item = _parse_one_open_return(text)
    bundle.replacement_no_refund = _parse_replacement_no_refund(text)


def _parse_change_of_mind_window(text: str) -> int | None:
    text = _normalize(text)
    candidates: list[int | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        relevant = ("return" in lower or "accepted" in lower) and (
            "change of mind" in lower
            or _has_any_lower(lower, ("no longer wants", "does not want", "changed mind", "don't like"))
        )
        if not relevant:
            continue
        numbers = _delivery_window_numbers(clause)
        if not numbers:
            candidates.append(None)
            continue
        candidates.append(_unique_ints(numbers))

    if not candidates or any(value is None for value in candidates):
        return None
    distinct = {int(value) for value in candidates if value is not None}
    if len(distinct) != 1:
        return None
    return next(iter(distinct))


def _parse_fault_window(text: str) -> int | None:
    text = _normalize(text)
    fault_words = ("damaged", "defective", "wrong", "faulty", "broken", "not working", "not as described")
    candidates: list[int | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if not _has_any_lower(lower, fault_words):
            continue
        if "return" not in lower and "accepted" not in lower and "exchange" not in lower:
            continue
        numbers = _delivery_window_numbers(clause)
        if not numbers:
            if "day" in lower and ("delivery" in lower or "return" in lower or "accepted" in lower):
                candidates.append(None)
            continue
        candidates.append(_unique_ints(numbers))

    if not candidates or any(value is None for value in candidates):
        return None
    distinct = {int(value) for value in candidates if value is not None}
    if len(distinct) != 1:
        return None
    return next(iter(distinct))


def _parse_final_sale_change_of_mind(text: str) -> bool | None:
    blocked_phrases = (
        "unless", "except", "cannot", "can't", "not returnable",
        "not be returned", "not allowed", "not eligible",
    )
    allowed_phrases = (
        "final sale items may be returned", "including final sale",
        "final sale allowed", "final sale can be returned",
        "final sale is returnable", "may be returned",
    )

    values: list[bool | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if not ("change of mind" in lower and "final sale" in lower and "return" in lower):
            continue

        blocked = _has_any_lower(lower, blocked_phrases)
        allowed = _has_any_lower(lower, allowed_phrases) and not blocked
        if blocked and not allowed:
            values.append(True)
        elif allowed and not blocked:
            values.append(False)
        else:
            values.append(None)

    return _agreed_truth(values)


def _parse_final_sale_fault(text: str) -> bool | None:
    text = _normalize(text)
    fault_words = ("damaged", "defective", "wrong", "faulty", "broken", "not working")
    allowed_phrases = (
        "items included", "including final sale", "even final sale",
        "final sale allowed", "final sale can be returned", "may be returned",
    )
    blocked_phrases = (
        "not included", "excluded", "cannot", "can't", "not returnable", "not allowed",
    )

    values: list[bool | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if not _has_any_lower(lower, fault_words):
            continue
        if "return" not in lower and "accepted" not in lower:
            continue
        if "final sale" not in lower and "including final sale" not in lower:
            # Not a final-sale clause; ignore for this rule.
            continue

        allowed = _has_any_lower(lower, allowed_phrases)
        blocked = _has_any_lower(lower, blocked_phrases)
        if allowed and not blocked:
            values.append(True)
        elif blocked and not allowed:
            values.append(False)
        else:
            values.append(None)

    return _agreed_truth(values)


def _parse_delivered_only(text: str) -> bool | None:
    values: list[bool | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if "return" not in lower:
            continue
        if "only after they are delivered" in lower or "only after delivery" in lower:
            values.append(True)
        elif "before delivery" in lower and "may be returned" in lower:
            values.append(False)
    return _agreed_truth(values)


def _parse_one_open_return(text: str) -> bool | None:
    values: list[bool | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if "one return per item" in lower:
            values.append(True)
        elif "multiple open returns" in lower and "allowed" in lower:
            values.append(False)
    return _agreed_truth(values)


def _parse_replacement_no_refund(text: str) -> bool | None:
    values: list[bool | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if "replacement" not in lower:
            continue
        if "do not refund" in lower or "never refund" in lower:
            values.append(True)
        elif "refund the replacement" in lower:
            values.append(False)
    return _agreed_truth(values)


def _parse_refunds(bundle: PolicyBundle, text: str) -> None:
    text = _normalize(text)
    bundle.no_refund_for_delivery_delay = _parse_no_delay_refund(text)
    bundle.payment_failure_escalate = _parse_payment_failure(text)
    bundle.refund_fault_items_only = _parse_fault_items_only(text)
    bundle.refund_requires_open_return = _parse_open_return_required(text)
    bundle.refund_item_price_limit = _parse_item_price_limit(text)
    bundle.change_of_mind_no_refund = _parse_change_of_mind_no_refund(text)


def _parse_no_delay_refund(text: str) -> bool | None:
    no_refund_phrases = (
        "not compensated", "no refund", "never refund", "do not refund", "not refunded",
    )
    refund_phrases = (
        "compensated with refunds", "refunded for delays",
        "refunds are available for delays", "refund delivery delays",
        "refund for delivery delay", "delay refund",
    )

    values: list[bool | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if "delay" not in lower or "refund" not in lower:
            continue
        if "delivery" not in lower and "late" not in lower and "courier" not in lower:
            continue

        no_refund = _has_any_lower(lower, no_refund_phrases)
        refund = _has_any_lower(lower, refund_phrases) and not no_refund
        if no_refund and not refund:
            values.append(True)
        elif refund and not no_refund:
            values.append(False)
        else:
            values.append(None)

    return _agreed_truth(values)


def _parse_payment_failure(text: str) -> bool | None:
    payment_words = ("payment system", "payment gateway", "payment unavailable", "payment fails", "payment failure", "payment issue")
    escalation_words = ("escalate", "hand the case", "tell the customer", "notify the customer")
    no_retry_words = ("instead of retrying", "do not retry", "do not try again", "never retry", "without retrying")
    positive_retry_words = ("retry the payment", "retry payment", "try again", "retry")
    no_escalation_words = ("do not escalate", "never escalate", "no escalation")

    values: list[bool | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if not _has_any_lower(lower, payment_words):
            continue
        if "refund" not in lower and "escalat" not in lower and "retry" not in lower:
            continue

        no_retry = _has_any_lower(lower, no_retry_words)
        escalation = _has_any_lower(lower, escalation_words)
        no_escalation = _has_any_lower(lower, no_escalation_words)
        positive_retry = _has_any_lower(lower, positive_retry_words) and not no_retry

        if escalation and no_retry and not no_escalation and not positive_retry:
            values.append(True)
        elif positive_retry or no_escalation:
            values.append(False)
        else:
            values.append(None)

    return _agreed_truth(values)


def _parse_fault_items_only(text: str) -> bool | None:
    values: list[bool | None] = []
    for clause in _clauses(text, ("refund", "damaged")):
        lower = clause.lower()
        if "only for" in lower and _has_any_lower(lower, ("defective", "wrong", "faulty")):
            values.append(True)
        elif "refund any item" in lower:
            values.append(False)
    return _agreed_truth(values)


def _parse_open_return_required(text: str) -> bool | None:
    values: list[bool | None] = []
    for clause in _clauses(text, ("refund", "open return")):
        lower = clause.lower()
        if "open return" in lower:
            values.append(True)
        elif "without a return" in lower:
            values.append(False)
    return _agreed_truth(values)


def _parse_item_price_limit(text: str) -> bool | None:
    values: list[bool | None] = []
    for clause in _clauses(text, ("refund", "price")):
        lower = clause.lower()
        if "only up to the price paid" in lower or "not more than the price paid" in lower:
            values.append(True)
        elif "full order total" in lower:
            values.append(False)
    return _agreed_truth(values)


def _parse_change_of_mind_no_refund(text: str) -> bool | None:
    values: list[bool | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if "change of mind" not in lower or "refund" not in lower:
            continue
        if "warehouse" in lower and ("never refund" in lower or "do not refund" in lower):
            values.append(True)
        elif "refund when the return is opened" in lower and "do not" not in lower:
            values.append(False)
    return _agreed_truth(values)


def _parse_privacy(bundle: PolicyBundle, text: str) -> None:
    text = _normalize(text)
    values_account: list[bool | None] = []
    values_data: list[bool | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if "escalat" not in lower:
            continue
        if "change account details" in lower or "account details" in lower:
            if "do not escalate" in lower or "never escalate" in lower:
                values_account.append(False)
            else:
                values_account.append(True)
        if "delete or export personal data" in lower or "personal data" in lower:
            if "do not escalate" in lower or "never escalate" in lower:
                values_data.append(False)
            else:
                values_data.append(True)
    bundle.account_changes_escalate = _agreed_truth(values_account)
    bundle.personal_data_requests_escalate = _agreed_truth(values_data)


def _parse_shipping(bundle: PolicyBundle, text: str) -> None:
    text = _normalize(text)
    values: list[bool | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if "address" not in lower:
            continue
        if "escalat" in lower or "cannot be changed" in lower or "can't be changed" in lower:
            if "do not escalate" in lower or "never escalate" in lower:
                values.append(False)
            elif "escalat" in lower or "cannot be changed" in lower or "can't be changed" in lower:
                values.append(True)
            else:
                values.append(None)
    bundle.address_changes_escalate = _agreed_truth(values)


def _parse_escalation(bundle: PolicyBundle, text: str) -> None:
    text = _normalize(text)
    positive_phrases = (
        "do not escalate what you can resolve",
        "only escalate when",
        "escalate when the customer needs something no tool can do",
        "escalate when no tool can",
    )
    values: list[bool | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if "escalat" not in lower:
            continue
        if _has_any_lower(lower, positive_phrases):
            values.append(True)
        elif "escalate everything" in lower or "always escalate" in lower:
            values.append(False)
        elif "do not escalate" in lower or "never escalate" in lower:
            values.append(False)
        else:
            # Relevant escalation clause but unsupported wording.
            values.append(None)
    bundle.escalate_only_when_needed = _agreed_truth(values)
