"""The only Stage 2 module allowed to execute mutating store tools.

Writes are run from a pure Decision produced by agent.decisions. Every call goes
through CaseContext's audited write-action gate, is counted in the process-local
ledger, and is followed by a read-back verification when possible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .context import (
    TIME_LIMIT_ERROR,
    WRITE_TOOLS,
    CaseContext,
    SecurityError,
    ToolOutcome,
)
from .decisions import Decision


@dataclass(frozen=True)
class ExecutionResult:
    ok: bool
    outcomes: tuple[ToolOutcome, ...] = ()
    verified: bool = False
    error: str | None = None
    details: dict[str, Any] | None = None


def is_payment_outage(error: str | None) -> bool:
    """Recognize the store's payment-failure error without guessing about other writes."""

    value = str(error or "").lower()
    return (
        "payment system is unavailable" in value
        or "refunds cannot be issued" in value
        or "payment system could not" in value
    )


def already_escalated(ctx: CaseContext) -> bool:
    """Prevent duplicate escalation tickets within a reliably tracked case."""

    if not ctx.ledger.reliable:
        return False
    return any(
        item.get("tool") == "escalate" and item.get("ok")
        for item in ctx.ledger.write_log
    )


def execute(ctx: CaseContext, decision: Decision) -> ExecutionResult:
    """Execute one authorized decision, then verify its observable result."""

    if decision.kind != "write" or not decision.write_steps:
        return ExecutionResult(ok=False, error="no write action to execute")

    if not ctx.ledger.reliable:
        return ExecutionResult(ok=False, error="write authority is unavailable for this case")

    if any(step.tool not in WRITE_TOOLS for step in decision.write_steps):
        return ExecutionResult(ok=False, error="decision contains a non-write tool")

    if len(decision.write_steps) > 2:
        return ExecutionResult(ok=False, error="too many writes in one action")

    if any(step.tool == "escalate" for step in decision.write_steps) and already_escalated(ctx):
        return ExecutionResult(ok=False, error="this case was already escalated")

    # A failed write made no state change. The refunds policy still requires an
    # escalation after a payment outage, so that one follow-up write is allowed.
    follow_up = any(step.tool == "escalate" for step in decision.write_steps)
    try:
        ctx.begin_write_action(len(decision.write_steps), allow_after_failure=follow_up)
    except SecurityError as exc:
        return ExecutionResult(ok=False, error=str(exc))

    outcomes: list[ToolOutcome] = []
    try:
        for step in decision.write_steps:
            outcome = ctx.call_write_tool(step.tool, dict(step.args))
            outcomes.append(outcome)
            if not outcome.ok:
                break
    finally:
        ctx.end_write_action()

    failed = next((outcome for outcome in outcomes if not outcome.ok), None)
    if failed is not None:
        return ExecutionResult(
            ok=False,
            outcomes=tuple(outcomes),
            error=failed.error or "a write failed",
        )

    if len(outcomes) != len(decision.write_steps):
        return ExecutionResult(
            ok=False,
            outcomes=tuple(outcomes),
            error="write action stopped before all steps completed",
        )

    verified, details, error = _verify(ctx, decision, tuple(outcomes))
    if not verified:
        return ExecutionResult(
            ok=False,
            outcomes=tuple(outcomes),
            verified=False,
            error=error,
            details=details,
        )

    return ExecutionResult(
        ok=True,
        outcomes=tuple(outcomes),
        verified=True,
        details=details,
    )


def _verify(
    ctx: CaseContext,
    decision: Decision,
    outcomes: tuple[ToolOutcome, ...],
) -> tuple[bool, dict[str, Any], str | None]:
    """Read back the state that the write was supposed to change."""

    request = decision.verify or {}
    kind = str(request.get("kind", ""))
    order_id = str(request.get("order_id", ""))

    if kind == "escalate":
        result = outcomes[-1].result if outcomes else None
        if not isinstance(result, dict) or not str(result.get("ticket_id", "")).strip():
            return False, {}, "escalation did not return a ticket"
        return True, {"ticket_id": str(result["ticket_id"])}, None

    if not order_id:
        return False, {}, "verification target is missing"

    order, status = ctx.get_owned_order(order_id)
    if status == "timeout":
        return False, {}, TIME_LIMIT_ERROR
    if status != "owned" or order is None:
        return False, {}, "could not re-read the order after the write"

    if kind == "cancelled":
        if str(order.get("status", "")).strip() != "cancelled":
            return False, {}, "the order was not cancelled"
        return True, {"order_id": order_id}, None

    item_id = str(request.get("item_id", ""))
    returns = [ret for ret in (order.get("returns") or []) if isinstance(ret, dict)]
    matching = [
        ret for ret in returns
        if str(ret.get("item_id")) == item_id and str(ret.get("status")) == "open"
    ]
    if not matching:
        return False, {}, "the return was not opened"

    if kind == "return":
        return True, {"order_id": order_id, "item_id": item_id}, None

    if kind == "return_refund":
        wanted = int(request.get("amount", 0))
        refunds = [r for r in (order.get("refunds") or []) if isinstance(r, dict)]
        agent_refunds = [
            r for r in refunds
            if str(r.get("source", "")) == "agent" and abs(int(r.get("amount", 0)) - wanted) <= 1
        ]
        if not agent_refunds:
            return False, {}, "the refund was not recorded for the expected amount"
        return True, {"order_id": order_id, "item_id": item_id, "amount": wanted}, None

    return False, {}, "unsupported verification kind"
