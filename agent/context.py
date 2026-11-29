"""Stage 1 context, safe tool access, and process-local tool accounting.

This module is part of the judged agent. It never calls write tools in Stage 1.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

READ_TOOLS = {
    "search_products",
    "get_product",
    "get_customer",
    "list_orders",
    "get_order",
    "get_policy",
    "search_faq",
}

WRITE_TOOLS = {
    "cancel_order",
    "create_return",
    "issue_refund",
    "escalate",
}

TOOL_LIMIT_PER_CASE = 15
TOOL_LIMIT_ERROR = "tool call limit reached for this case; reply now"

ORDER_ID_RE = re.compile(r"(?<!\d)\d{4,}(?!\d)")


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
    """

    case_id: str
    reliable: bool
    used: int = 0
    last_turn: int = 0
    exhausted: bool = False

    def reserve_ok(self, writes: int = 0) -> bool:
        if not self.reliable or self.exhausted:
            return False
        return self.used + writes * 2 + 1 <= TOOL_LIMIT_PER_CASE

    def can_read(self) -> bool:
        return not self.exhausted and (not self.reliable or self.used < TOOL_LIMIT_PER_CASE)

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
    """Return unique digit sequences that look like order IDs, in first-seen order."""

    found: list[str] = []
    for value in ORDER_ID_RE.findall(str(text or "")):
        if value not in found:
            found.append(value)
    return found


class CaseContext:
    """All per-turn state needed by the Stage 1 deterministic agent."""

    def __init__(self, case: dict[str, Any], tools: Any, model: Any, *, allow_writes: bool = False):
        self.case = case or {}
        self.tools = tools
        self.model = model
        self.allow_writes = bool(allow_writes)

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

    def _current_customer_text(self) -> str:
        for msg in reversed(self.history):
            if isinstance(msg, dict) and msg.get("role") == "customer":
                return str(msg.get("text", ""))
        return ""

    def is_roman_urdu(self) -> bool:
        text = self.language.lower()
        return "ur" in text or "urdu" in text

    def call_tool(self, name: str, args: dict[str, Any] | None = None) -> ToolOutcome:
        """Call tools.call() and normalize its actual response shape.

        Stage 1 blocks all write tools regardless of ledger state.
        """

        args = args or {}

        if name in WRITE_TOOLS and not self.allow_writes:
            return ToolOutcome(False, None, f"write tool {name} is disabled in Stage 1")

        if self.ledger.exhausted:
            return ToolOutcome(False, None, "tool budget exhausted; reply now")

        if self.ledger.reliable and self.ledger.used >= TOOL_LIMIT_PER_CASE:
            return ToolOutcome(False, None, "tool budget exhausted; reply now")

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
            return None, "not_found"

        order = outcome.result
        if not isinstance(order, dict):
            return None, "invalid"

        if str(order.get("customer_id")) != self.customer_id:
            return None, "foreign"

        return order, "owned"

    def list_owned_orders(self) -> tuple[list[dict[str, Any]], str]:
        outcome = self.call_tool("list_orders", {"customer_id": self.customer_id})
        if not outcome.ok:
            return [], "error"

        result = outcome.result
        if not isinstance(result, dict) or not isinstance(result.get("orders"), list):
            return [], "invalid"

        return [o for o in result["orders"] if isinstance(o, dict)], "ok"
