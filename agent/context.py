"""Stage 2 context, safe tool access, and process-local budget accounting.

Read tools are available normally. Write tools are reachable only through an
explicit, audited write action started by agent.actions; they stay blocked
everywhere else, including on process restart or unknown tool usage.
"""

from __future__ import annotations

import copy
import re
import time
from dataclasses import dataclass, field
from typing import Any

WRITE_TOOLS = {
    "cancel_order",
    "create_return",
    "issue_refund",
    "escalate",
}

READ_TOOLS = {
    "search_products",
    "get_product",
    "get_customer",
    "list_orders",
    "get_order",
    "get_policy",
    "search_faq",
}

TOOL_LIMIT_PER_CASE = 15
TOOL_LIMIT_ERROR = "tool call limit reached for this case; reply now"

# The competition allows 60 seconds per message. Tools can block for up to 30
# seconds each, so this reserve leaves time for a final validated reply. It
# cannot interrupt a synchronous call already in flight.
MESSAGE_TIME_BUDGET_SECONDS = 50.0
MIN_TOOL_TIME_SECONDS = 5.0
FINAL_RESPONSE_RESERVE_SECONDS = 1.5
TIME_LIMIT_ERROR = "execution time budget exhausted; reply now"

# A compound return+refund is the only supported two-write action. All other
# decisions may perform at most one write, and a case may perform at most two
# successful writes in total. One failed write is tolerated so the policy's
# "tell and escalate, do not retry" rule can still run after a payment outage.
MAX_WRITES_PER_CASE = 2
MAX_WRITES_PER_ACTION = 2
MAX_FAILED_WRITES_PER_CASE = 1

# Order IDs come from explicit order references or from a standalone number
# validated against the verified customer's own orders. Plain dates, years,
# prices, quantities, and phone numbers are not order IDs.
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


class SecurityError(Exception):
    """Raised when code tries to bypass the write-action gate."""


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
    CaseContext.call_tool(). Writes are additionally gated on that reliability.
    """

    case_id: str
    reliable: bool
    used: int = 0
    last_turn: int = 0
    exhausted: bool = False
    writes: int = 0  # successful writes only; a failed write changes no store state
    failed_writes: int = 0
    write_log: list[dict[str, Any]] = field(default_factory=list)

    def record_call(self) -> None:
        if self.reliable:
            self.used += 1

    def record_write(self, name: str, ok: bool) -> None:
        if not self.reliable:
            return
        if ok:
            self.writes += 1
        else:
            self.failed_writes += 1
        self.write_log.append({"tool": name, "ok": bool(ok), "turn": self.last_turn})


_LEDGER: BudgetLedger | None = None

# Successful read results are reused inside one case so the SDK tool conversation
# and deterministic reply construction do not spend the case's tool budget twice.
# The cache lives on the supplied tools object, so it cannot survive into another
# case, and writes always clear it before verification reads.
_READ_CACHE_ATTR = "_kinara_read_cache"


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
        candidate = match.group(1)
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
    """All per-turn state needed by the Stage 2 policy-first agent."""

    def __init__(self, case: dict[str, Any], tools: Any, model: Any, *, allow_writes: bool = False):
        self.case = case or {}
        self.tools = tools
        self.allow_writes = bool(allow_writes)
        # The model argument is accepted to preserve the competition interface.
        # Stage 2 still makes no model calls; all decisions are deterministic.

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
        self._read_cache = getattr(tools, _READ_CACHE_ATTR, None)
        if not isinstance(self._read_cache, dict):
            self._read_cache = {}
            try:
                setattr(tools, _READ_CACHE_ATTR, self._read_cache)
            except Exception:
                pass
        self.deadline = time.monotonic() + MESSAGE_TIME_BUDGET_SECONDS
        self._owned_order_ids: set[str] | None = None

        self.write_action_active = False
        self.write_action_max = 0
        self.write_action_start_writes = 0
        self.write_armed = False

    def _current_customer_text(self) -> str:
        for msg in reversed(self.history):
            if isinstance(msg, dict) and msg.get("role") == "customer":
                return str(msg.get("text", ""))
        return ""

    def remaining_seconds(self) -> float:
        return self.deadline - time.monotonic()

    def has_time_for_tool(self, reserve: float = FINAL_RESPONSE_RESERVE_SECONDS) -> bool:
        """Return True only when a new tool call leaves time for a safe reply.

        This is a preflight guard. It cannot interrupt a synchronous tool call
        already in progress; tools.py owns the per-call timeout behavior.
        """
        return self.remaining_seconds() >= (MIN_TOOL_TIME_SECONDS + max(0.0, reserve))

    def call_tool(self, name: str, args: dict[str, Any] | None = None) -> ToolOutcome:
        """Call tools.call() and normalize its actual response shape.

        Write tools stay blocked unless agent.actions has opened an audited
        write action and armed this context for that one call.
        """

        args = args or {}

        if name in WRITE_TOOLS and not self.write_armed:
            return ToolOutcome(False, None, "write tool is blocked outside an authorized write action")

        if self.ledger.exhausted:
            return ToolOutcome(False, None, "tool budget exhausted; reply now")

        if self.ledger.reliable and self.ledger.used >= TOOL_LIMIT_PER_CASE:
            return ToolOutcome(False, None, "tool budget exhausted; reply now")

        cache_key = None
        if name in READ_TOOLS:
            cache_key = name + ":" + repr(sorted(args.items(), key=lambda item: item[0]))
            if cache_key in self._read_cache:
                return ToolOutcome(True, copy.deepcopy(self._read_cache[cache_key]), None)

        if not self.has_time_for_tool():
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
            if cache_key is not None:
                self._read_cache[cache_key] = copy.deepcopy(raw.get("result"))
            return ToolOutcome(True, raw.get("result"), None)

        error = str(raw.get("error") or "tool failed")
        if TOOL_LIMIT_ERROR.lower() in error.lower():
            self.ledger.exhausted = True
        return ToolOutcome(False, None, error)

    def begin_write_action(
        self, max_writes: int = 1, *, allow_after_failure: bool = False
    ) -> None:
        """Open the only gate through which a write tool may be called."""

        if not self.allow_writes:
            raise SecurityError("writes are not enabled for this agent")
        if not self.ledger.reliable:
            raise SecurityError("write authority is unavailable after a process restart")
        if self.write_action_active:
            raise SecurityError("a write action is already active")
        if self.ledger.writes >= MAX_WRITES_PER_CASE:
            raise SecurityError("the per-case write limit has been reached")
        if (
            self.ledger.failed_writes >= MAX_FAILED_WRITES_PER_CASE
            and not allow_after_failure
        ):
            raise SecurityError("a write already failed for this case; reply now")

        self.write_action_active = True
        self.write_action_start_writes = self.ledger.writes
        self.write_action_max = min(
            max(1, int(max_writes)),
            MAX_WRITES_PER_ACTION,
            MAX_WRITES_PER_CASE - self.ledger.writes,
        )

    def end_write_action(self) -> None:
        self.write_action_active = False
        self.write_action_max = 0
        self.write_action_start_writes = 0
        self.write_armed = False

    def call_write_tool(self, name: str, args: dict[str, Any] | None = None) -> ToolOutcome:
        """Call a write tool only inside an active authorized write action."""

        if name not in WRITE_TOOLS:
            return ToolOutcome(False, None, f"not a write tool: {name}")
        if not self.write_action_active:
            return ToolOutcome(False, None, "no authorized write action is active")
        if self.ledger.writes - self.write_action_start_writes >= self.write_action_max:
            return ToolOutcome(False, None, "write action limit reached; reply now")

        self.write_armed = True
        try:
            outcome = self.call_tool(name, args)
        finally:
            self.write_armed = False

        self.ledger.record_write(name, outcome.ok)
        if outcome.ok:
            # Never let a pre-write read survive a successful state change.
            self._read_cache.clear()
            sdk_cache = getattr(self, "_sdk_read_cache", None)
            if isinstance(sdk_cache, dict):
                sdk_cache.clear()
        return outcome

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

    def get_product(self, product_id: str) -> tuple[dict[str, Any] | None, str]:
        outcome = self.call_tool("get_product", {"product_id": str(product_id)})
        if not outcome.ok:
            if outcome.error == TIME_LIMIT_ERROR:
                return None, "timeout"
            return None, "not_found"
        if not isinstance(outcome.result, dict):
            return None, "invalid"
        return outcome.result, "ok"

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


def _looks_like_non_order_number(text: str, candidate: str) -> bool:
    """Reject obvious date/year/price/quantity/phone-like numbers when ambiguous."""
    value = str(text or "")
    cand = str(candidate or "")
    if not cand.isdigit():
        return True

    # Explicit date patterns around the candidate.
    if re.search(rf"\b{re.escape(cand)}[-/]\d{{1,2}}(?:[-/]\d{{1,2}})?\b", value):
        return True
    if re.search(rf"\b\d{{1,2}}[-/]{re.escape(cand)}(?:[-/]\d{{1,2}})?\b", value):
        return True
    if re.search(rf"\b\d{{4}}[-/]\d{{1,2}}[-/]{re.escape(cand)}\b", value):
        return True

    # Phone-like or long numeric strings should not become order IDs.
    if re.search(rf"(?<!\d)[+()]?\d*{re.escape(cand)}\d{{3,}}(?!\d)", value):
        return True
    # Currency/price/quantity cues near number.
    if re.search(rf"(?:rs\.?|pkr|rupees|price|cost|qty|quantity|x)\s*{re.escape(cand)}\b", value, re.I):
        return True
    if re.search(rf"\b{re.escape(cand)}\s*(?:rs\.?|pkr|rupees|pcs|pieces|units?)\b", value, re.I):
        return True

    # Common year mentions are not order IDs unless validated as owned.
    if len(cand) == 4 and cand.startswith("20"):
        if re.search(rf"\b(?:in|since|year|saal)\s+{re.escape(cand)}\b", value, re.I):
            return True
    return False


def collect_order_candidates(ctx: CaseContext) -> list[str]:
    """Collect valid order targets without inventing IDs from random numbers."""
    ids = find_order_ids(ctx.current_text)
    if ids:
        owned = ctx.owned_order_ids()
        filtered: list[str] = []
        for oid in ids:
            if owned and oid in owned:
                filtered.append(oid)
                continue
            if _looks_like_non_order_number(ctx.current_text, oid):
                # Keep only if it is a known owned order; otherwise ignore.
                if owned and oid in owned:
                    filtered.append(oid)
                continue
            filtered.append(oid)
        # If all explicit refs were obviously non-order numbers and none owned, ignore.
        return filtered

    bare = BARE_ORDER_ID_RE.match(ctx.current_text)
    if bare is None:
        return []

    candidate = bare.group(1)
    if _looks_like_non_order_number(ctx.current_text, candidate):
        return []
    if candidate in ctx.owned_order_ids():
        return [candidate]
    return []
