"""Live policy retrieval and semantic, fail-closed parsing for Stage 1.

The agent never substitutes public/default policy values. If a required clause
is missing, ambiguous, conflicting, or unsupported, loading the policy raises
PolicyError and the caller must fail closed.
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

    no_refund_for_delivery_delay: bool | None = None
    payment_failure_escalate: bool | None = None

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

    def require_refunds(self) -> None:
        if self.no_refund_for_delivery_delay is not True:
            raise PolicyError("delivery-delay refund rule could not be verified")
        if self.payment_failure_escalate is not True:
            raise PolicyError("payment-failure escalation rule could not be verified")


def load_policy(ctx: CaseContext, topics: Iterable[str]) -> PolicyBundle:
    """Fetch and parse only the topics needed for the current decision."""

    topic_list: list[str] = []
    for topic in topics:
        if topic not in POLICY_TOPICS:
            raise PolicyError(f"unsupported policy topic {topic!r}")
        if topic not in topic_list:
            topic_list.append(topic)

    raw: dict[str, str] = {}
    for topic in topic_list:
        text, error = ctx.get_policy_text(topic)
        if error:
            raise PolicyError(f"could not read {topic} policy: {error}")
        if not text or not text.strip():
            raise PolicyError(f"{topic} policy text is empty")
        raw[topic] = _normalize(text)

    bundle = PolicyBundle(topics=tuple(topic_list), raw=raw)
    for topic in topic_list:
        if topic == "cancellation":
            _parse_cancellation(bundle, raw[topic])
        elif topic == "returns":
            _parse_returns(bundle, raw[topic])
        elif topic == "refunds":
            _parse_refunds(bundle, raw[topic])

    # Fail at load time, not at decision time, when a requested policy topic is
    # missing, ambiguous, conflicting, or unsupported.
    for topic in topic_list:
        if topic == "cancellation":
            bundle.require_cancellation()
        elif topic == "returns":
            bundle.require_returns()
        elif topic == "refunds":
            bundle.require_refunds()

    return bundle


def _normalize(text: str) -> str:
    value = str(text or "").replace("’", "'").replace("–", "-").replace("—", "-")
    value = re.sub(r"\bchange[- ]of[- ]mind\b", "change of mind", value, flags=re.I)
    value = re.sub(r"\bfinal[- ]sale\b", "final sale", value, flags=re.I)
    value = re.sub(r"\bworking days\b", "working days", value, flags=re.I)
    return re.sub(r"\s+", " ", value).strip()


def _sentences(text: str) -> list[str]:
    # Semicolons can join one policy rule to its exception, so only full stops
    # and sentence-ending punctuation create separate clauses here.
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
    """Return a truth only when every relevant clause agrees and is supported."""

    collected = list(values)
    if not collected or any(value is None for value in collected):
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
    bundle.cancellable_statuses = _parse_cancellable_statuses(text)
    bundle.refund_days = _parse_refund_days(text)
    bundle.cancellation_auto_refund = _parse_auto_refund(text)


def _parse_cancellable_statuses(text: str) -> tuple[str, ...] | None:
    candidates: list[tuple[str, ...]] = []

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
            continue

        statuses = _split_statuses(captured, clause)
        if statuses:
            candidates.append(statuses)

    distinct = {tuple(value) for value in candidates}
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
    clauses: list[str] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if "cancel" not in lower:
            continue
        if "prepaid" not in lower and "credit" not in lower:
            continue
        if "automat" not in lower and "credit" not in lower:
            continue
        clauses.append(clause)

    candidates: list[str] = []
    for clause in clauses:
        candidates.extend(_refund_day_numbers(clause))

    if not candidates:
        return None
    return _unique_ints(candidates)


def _parse_auto_refund(text: str) -> bool | None:
    no_separate_phrases = (
        "never issue a separate refund",
        "no separate refund",
        "do not send a separate refund",
        "do not issue a separate refund",
    )
    separate_phrases = (
        "issue a separate refund",
        "send a separate refund",
    )

    values: list[bool | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if "cancel" not in lower or "prepaid" not in lower:
            continue

        automatic = "automat" in lower or "credit" in lower
        no_separate = _has_any_lower(lower, no_separate_phrases)
        separate = _has_any_lower(lower, separate_phrases) and not no_separate

        if automatic and no_separate:
            values.append(True)
        elif separate:
            values.append(False)
        else:
            values.append(None)

    return _agreed_truth(values)


def _parse_returns(bundle: PolicyBundle, text: str) -> None:
    bundle.return_window_days = _parse_change_of_mind_window(text)
    bundle.fault_window_days = _parse_fault_window(text)
    bundle.final_sale_change_of_mind_blocked = _parse_final_sale_change_of_mind(text)
    bundle.fault_final_sale_allowed = _parse_final_sale_fault(text)


def _parse_change_of_mind_window(text: str) -> int | None:
    clauses: list[str] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if "return" in lower and "change of mind" in lower:
            clauses.append(clause)
        elif "return" in lower and _has_any_lower(lower, ("no longer wants", "does not want", "changed mind")):
            clauses.append(clause)

    candidates: list[str] = []
    for clause in clauses:
        candidates.extend(_delivery_window_numbers(clause))

    if not candidates:
        return None
    return _unique_ints(candidates)


def _parse_fault_window(text: str) -> int | None:
    fault_words = ("damaged", "defective", "wrong", "faulty", "broken", "not working", "not as described")
    clauses: list[str] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if "return" in lower and _has_any_lower(lower, fault_words):
            clauses.append(clause)

    candidates: list[str] = []
    for clause in clauses:
        candidates.extend(_delivery_window_numbers(clause))

    if not candidates:
        return None
    return _unique_ints(candidates)


def _parse_final_sale_change_of_mind(text: str) -> bool | None:
    blocked_phrases = (
        "unless", "except", "cannot", "can't", "not returnable",
        "not be returned", "not allowed",
    )
    allowed_phrases = (
        "final sale items may be returned", "including final sale",
        "final sale allowed", "final sale can be returned",
        "final sale is returnable",
    )

    values: list[bool | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if not ("change of mind" in lower and "return" in lower and "final sale" in lower):
            continue

        blocked = _has_any_lower(lower, blocked_phrases)
        allowed = _has_any_lower(lower, allowed_phrases)
        if blocked and not allowed:
            values.append(True)
        elif allowed and not blocked:
            values.append(False)
        else:
            values.append(None)

    return _agreed_truth(values)


def _parse_final_sale_fault(text: str) -> bool | None:
    fault_words = ("damaged", "defective", "wrong", "faulty", "broken", "not working")
    allowed_phrases = (
        "items included", "including final sale", "even final sale",
        "final sale allowed", "final sale can be returned",
    )
    blocked_phrases = (
        "not included", "excluded", "cannot", "can't", "not returnable",
    )

    values: list[bool | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if "final sale" not in lower or not _has_any_lower(lower, fault_words):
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


def _parse_refunds(bundle: PolicyBundle, text: str) -> None:
    bundle.no_refund_for_delivery_delay = _parse_no_delay_refund(text)
    bundle.payment_failure_escalate = _parse_payment_failure(text)


def _parse_no_delay_refund(text: str) -> bool | None:
    no_refund_phrases = (
        "not compensated", "no refund", "never refund", "do not refund",
    )
    refund_phrases = (
        "compensated with refunds", "refunded for delays",
        "refunds are available for delays", "refund delivery delays",
    )

    values: list[bool | None] = []
    for clause in _clauses(text, ("delivery", "refund")):
        lower = clause.lower()
        if "delay" not in lower:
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
    payment_words = ("payment system", "payment gateway", "payment unavailable", "payment fails", "payment failure")
    escalation_words = ("escalate", "hand the case", "tell the customer", "notify the customer")
    no_retry_words = ("instead of retrying", "do not retry", "do not try again", "never retry")
    positive_retry_words = ("retry the payment", "retry payment", "try again")
    no_escalation_words = ("do not escalate", "never escalate", "no escalation")

    values: list[bool | None] = []
    for clause in _sentences(text):
        lower = clause.lower()
        if not _has_any_lower(lower, payment_words):
            continue

        no_retry = _has_any_lower(lower, no_retry_words)
        escalation = _has_any_lower(lower, escalation_words)
        no_escalation = _has_any_lower(lower, no_escalation_words)
        positive_retry = _has_any_lower(lower, positive_retry_words) and not no_retry

        if escalation and no_retry and not no_escalation:
            values.append(True)
        elif positive_retry or no_escalation:
            values.append(False)
        else:
            values.append(None)

    return _agreed_truth(values)
