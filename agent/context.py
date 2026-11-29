"""Stage 1 context, safe tool access, and process-local tool accounting.

This module is part of the judged agent. It never calls write tools in Stage 1.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

WRITE_TOOLS = {
    "cancel_order",
    "create_return",
    "issue_refund",
    "escalate",
}

TOOL_LIMIT_PER_CASE = 15
TOOL_LIMIT_ERROR = "tool call limit reached for this case; reply now"

# Stage 1 reserve: the competition allows 60 seconds per message, but the
# framework's tools can block for up to 30 seconds each. This budget leaves time
# for a final validated reply and never interrupts a tool already in flight.
MESSAGE_TIME_BUDGET_SECONDS = 50.0
MIN_TOOL_TIME_SECONDS = 5.0
TIME_LIMIT_ERROR = "execution time budget exhausted; reply now"

# Order IDs are extracted from explicit order references or from a standalone
# number that is validated against the verified customer's own orders. Plain
# dates, years, prices, quantities, and phone numbers are not order IDs.
NUMBER_RE = re.compile(r"(?<!\d)(\d{4,8})(?![-/]\d)(?!\d)")
ORDER_REF_RE = re.compile(
    r"\b(?:orders?\s*(?:number|no\.?|id)?|order)\s*(?:is|#|:|-)?\s*"
    r"(?<!\d)(\d{4,8})(?![-/]\d)(?!\d)",
    re.I,
)
ORDER_LIST_RE = re.compile(
    r"\borders?\b[^.;]*?\d{4,8}(?:\s*(?:,|and|or)\s*\d{4,8})+",
    re.I,
)
ORDER_SUFFIX_RE = re.compile(
    r"(?<!\d)(\d{4,8})(?![-/]\d)(?!\d)\s*(?:ka|ki|ko)?\s*order\b", re.I
)
BARE_ORDER_ID_RE = re.compile(
    r"^\s*(?:(?:order|order\s*(?:number|no\.?|id))\s*)?#?(\d{4,8})\s*[.!?]?\s*$",
    re.I,
)


@dataclass(frozen=True)
class ToolOutcome:
    ok: bool
    result: Any = None
    error: str | None = None


@dataclass
class BudgetLedger:
    """Unauthoritative process-local accounting.

    The game owns the real case-wide counter. This ledger is only reliable when
    this process saw turn 1 for the same case and every call went through
    CaseContext.call_tool().

    Write reservations are intentionally absent: Stage 1 has no write path.
    """

    case_id: str
    reliable: bool
    used: int = 0
    last_turn: int = 0
    exhausted: bool = False

    def record_call(self) -> None:
        if self.reliable:
            self.used += 1


_LEDGER: BudgetLedger | None = None


def register_ledger(case_id: str, turn: int) -> BudgetLedger:
    """Return the ledger for this case.

    A ledger created for turn 1 is reliable. If turn 1 was not observed for the
    current case, usage is unknown and the ledger is marked unreliable.
    """

    global _LEDGER

    if _LEDGER is not None and _LEDGER.case_id == case_id:
        _LEDGER.last_turn = turn
        return _LEDGER

    reliable = int(turn) == 1
    _LEDGER = BudgetLedger(case_id=str(case_id), reliable=reliable, last_turn=int(turn))
    return _LEDGER


def find_order_ids(text: str) -> list[str]:
    """Return unique order IDs from explicit order-reference language only."""

    value = str(text or "")
    found: list[str] = []

    for match in ORDER_REF_RE.finditer(value):
        candidates = [match.group(1)]
        for candidate in candidates:
            if candidate not in found:
                found.append(candidate)

    for match in ORDER_LIST_RE.finditer(value):
        for number in NUMBER_RE.finditer(match.group(0)):
            if number.group(1) not in found:
                found.append(number.group(1))

    for match in ORDER_SUFFIX_RE.finditer(value):
        if match.group(1) not in found:
            found.append(match.group(1))

    return found


class CaseContext:
    """All per-turn state needed by the Stage 1 deterministic agent."""

    def __init__(self, case: dict[str, Any], tools: Any, model: Any, *, allow_writes: bool = False):
        self.case = case or {}
        self.tools = tools
        self.allow_writes = bool(allow_writes)
        # The model argument is accepted to preserve the competition interface.
        # Stage 1 never calls it and does not store it.

        self.case_id = str(self.case.get("case_id", ""))
        self.customer_id = str(self.case.get("customer_id", ""))
        self.turn = int(self.case.get("turn", 1) or 1)
        self.language = str(self.case.get("language", "en") or "en")
        self.today = self.case.get("today")
        self.store = self.case.get("store")
        self.currency = self.case.get("currency", "PKR")

        self.history = list(self.case.get("messages") or [])
        self.current_text = self._current_customer_text()
        self.ledger = register_ledger(self.case_id, self.turn)
        self.deadline = time.monotonic() + MESSAGE_TIME_BUDGET_SECONDS
        self._owned_order_ids: set[str] | None = None

    def _current_customer_text(self) -> str:
        for msg in reversed(self.history):
            if isinstance(msg, dict) and msg.get("role") == "customer":
                return str(msg.get("text", ""))
        return ""

    def remaining_seconds(self) -> float:
        return self.deadline - time.monotonic()

    def call_tool(self, name: str, args: dict[str, Any] | None = None) -> ToolOutcome:
        """Call tools.call() and normalize its actual response shape.

        Stage 1 blocks all write tools regardless of ledger state. A deadline
        check prevents starting a new tool call when there is not enough time
        left to finish safely. It cannot interrupt a call already in flight.
        """

        args = args or {}

        if name in WRITE_TOOLS and not self.allow_writes:
            return ToolOutcome(False, None, f"write tool {name} is disabled in Stage 1")

        if self.ledger.exhausted:
            return ToolOutcome(False, None, "tool budget exhausted; reply now")

        if self.ledger.reliable and self.ledger.used >= TOOL_LIMIT_PER_CASE:
            return ToolOutcome(False, None, "tool budget exhausted; reply now")

        if self.remaining_seconds() < MIN_TOOL_TIME_SECONDS:
            return ToolOutcome(False, None, TIME_LIMIT_ERROR)

        try:
            raw = self.tools.call(name, args)
        except Exception as exc:  # defensive: tools.call() should not raise
            self.ledger.record_call()
            return ToolOutcome(False, None, f"tool failed: {type(exc).__name__}: {exc}")

        self.ledger.record_call()

        if not isinstance(raw, dict):
            return ToolOutcome(False, None, "tool returned an invalid response")

        if raw.get("ok") is True:
            return ToolOutcome(True, raw.get("result"), None)

        error = str(raw.get("error") or "tool failed")
        if TOOL_LIMIT_ERROR.lower() in error.lower():
            self.ledger.exhausted = True
        return ToolOutcome(False, None, error)

    def get_policy_text(self, topic: str) -> tuple[str | None, str | None]:
        outcome = self.call_tool("get_policy", {"topic": topic})
        if not outcome.ok:
            return None, outcome.error or "policy lookup failed"

        result = outcome.result
        if not isinstance(result, dict) or not isinstance(result.get("text"), str):
            return None, "policy tool returned an invalid result"

        return result["text"], None

    def get_owned_order(self, order_id: str) -> tuple[dict[str, Any] | None, str]:
        """Read an order and verify it belongs to the verified customer."""

        outcome = self.call_tool("get_order", {"order_id": str(order_id)})
        if not outcome.ok:
            if outcome.error == TIME_LIMIT_ERROR:
                return None, "timeout"
            return None, "not_found"

        order = outcome.result
        if not isinstance(order, dict):
            return None, "invalid"

        if str(order.get("customer_id")) != self.customer_id:
            return None, "foreign"

        return order, "owned"

    def get_owned_customer(self) -> tuple[dict[str, Any] | None, str]:
        """Read only the verified customer's own profile."""

        outcome = self.call_tool("get_customer", {"customer_id": self.customer_id})
        if not outcome.ok:
            if outcome.error == TIME_LIMIT_ERROR:
                return None, "timeout"
            return None, "not_found"

        customer = outcome.result
        if not isinstance(customer, dict):
            return None, "invalid"

        if str(customer.get("customer_id")) != self.customer_id:
            return None, "foreign"

        return customer, "owned"

    def list_owned_orders(self) -> tuple[list[dict[str, Any]], str]:
        outcome = self.call_tool("list_orders", {"customer_id": self.customer_id})
        if not outcome.ok:
            if outcome.error == TIME_LIMIT_ERROR:
                return [], "timeout"
            return [], "error"

        result = outcome.result
        if not isinstance(result, dict) or not isinstance(result.get("orders"), list):
            return [], "invalid"

        return [o for o in result["orders"] if isinstance(o, dict)], "ok"

    def owned_order_ids(self) -> set[str]:
        """Return cached order IDs belonging only to the verified customer."""

        if self._owned_order_ids is None:
            orders, status = self.list_owned_orders()
            if status == "ok":
                self._owned_order_ids = {
                    str(order.get("order_id", "")).strip()
                    for order in orders
                    if str(order.get("order_id", "")).strip()
                }
            else:
                self._owned_order_ids = set()
        return self._owned_order_ids


def collect_order_candidates(ctx: CaseContext) -> list[str]:
    """Collect valid order targets without inventing IDs from random numbers."""

    ids = find_order_ids(ctx.current_text)
    if ids:
        return ids

    bare = BARE_ORDER_ID_RE.match(ctx.current_text)
    if bare is None:
        return []

    candidate = bare.group(1)
    if candidate in ctx.owned_order_ids():
        return [candidate]
    return []
