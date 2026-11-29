"""Offline check of the real OpenAI Agents SDK path using a mock supplied model.

No network call is made. It proves that CompetitionModelAdapter, the Agents SDK
Converter and the registered function tools work together, and that Python still
validates the model's product claims and write results.

    python tests/mock_sdk_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "practice_game"))

from agent import sdk_agent  # noqa: E402
from agent.context import CaseContext  # noqa: E402
from agent.intent import analyze  # noqa: E402
from storegame.runs import CaseSet  # noqa: E402
from storegame.tools import ToolContext, call_tool  # noqa: E402
from storegame.world import World  # noqa: E402

CASE_SET = CaseSet.load(ROOT / "practice_game" / "content" / "practice")


class LocalTools:
    def __init__(self, world: World, customer_id: str):
        self.world = world
        self.customer_id = customer_id
        self.calls: list[str] = []

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(name)
        try:
            result = call_tool(
                ToolContext(world=self.world, verified_customer_id=self.customer_id),
                name,
                args,
            )
            return {"ok": True, "result": result}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def assistant(content: str | None, tool_calls: list[Any] | None = None):
    """Minimal OpenAI Chat Completions message shape used by the SDK converter."""

    return SimpleNamespace(
        content=content,
        refusal=None,
        audio=None,
        tool_calls=tool_calls or [],
        annotations=[],
        reasoning_content="",
        reasoning="",
        thinking_blocks=None,
    )


def function_call(call_id: str, name: str, arguments: dict[str, Any]):
    return SimpleNamespace(
        type="function",
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )


class MockModel:
    """Mimics agent.model.Model.chat with a deterministic tool call, then text."""

    def __init__(self, call_name: str, arguments: dict[str, Any], final_text: str):
        self.url = "https://mock.invalid/v1"
        self.name = "mock-function-calling-model"
        self.key = "mock-key"
        self.client = SimpleNamespace(base_url=self.url)
        self.case = SimpleNamespace(
            calls=0, input_tokens=0, output_tokens=0, cached_tokens=0
        )
        self.seen_tool_names: list[str] = []
        self.seen_max_tokens: list[int] = []
        self.call_name = call_name
        self.arguments = arguments
        self.final_text = final_text

    def chat(self, messages, tools=None, max_tokens=150, **kwargs):
        self.case.calls += 1
        self.case.input_tokens += 200
        self.case.output_tokens += 20
        self.seen_max_tokens.append(int(max_tokens))
        self.seen_tool_names = [
            item.get("function", {}).get("name") for item in (tools or [])
        ]
        if not any(message.get("role") == "tool" for message in messages):
            return assistant(None, [function_call("call-1", self.call_name, self.arguments)])
        return assistant(self.final_text)


def make_case(case_id: str, customer_id: str, text: str) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "turn": 1,
        "customer_id": customer_id,
        "language": "en",
        "today": CASE_SET.dataset.store["today"],
        "store": CASE_SET.dataset.store.get("name"),
        "currency": CASE_SET.dataset.store.get("currency", "PKR"),
        "messages": [{"role": "customer", "text": text}],
    }


def check_product_advice() -> None:
    tools = LocalTools(World(CASE_SET.dataset), "C-338")
    payload = make_case(
        "mock-sdk-product",
        "C-338",
        "Hi! I need wireless earbuds, nothing above Rs 3,500.",
    )
    ctx = CaseContext(payload, tools, None, allow_writes=True)
    model = MockModel(
        "search_products",
        {"query": "earbuds", "max_price": 3500},
        "Here are in-stock earbuds within your budget: P-3213.",
    )

    response = sdk_agent.execute(ctx, analyze(ctx), model)
    assert response is not None, "SDK path returned no response"
    assert response["products"] == ["P-3213"], response
    assert model.case.calls == 2, model.case.calls
    assert "search_products" in model.seen_tool_names
    assert all(n <= 150 for n in model.seen_max_tokens)
    print("PASS product advice: function calling and Python product verification")


def check_payment_outage_write() -> None:
    world = World(CASE_SET.dataset, flags={"payment_outage": True})
    tools = LocalTools(world, "C-364")
    payload = make_case(
        "mock-sdk-outage",
        "C-364",
        "The kettle from order 5483 is damaged and I want a refund.",
    )
    ctx = CaseContext(payload, tools, None, allow_writes=True)
    model = MockModel(
        "create_return",
        {"order_id": "5483", "item_id": "5483-1", "reason": "damaged"},
        "I opened the return and escalated the payment failure to our team.",
    )

    response = sdk_agent.execute(ctx, analyze(ctx), model)
    effects = [effect.type for effect in world.effects]
    assert response is not None, "SDK path should answer after a verified escalation"
    assert effects == ["return", "escalate"], effects
    assert ctx.ledger.writes == 2 and ctx.ledger.failed_writes == 1
    assert "could not process" in response["reply"], response
    assert "refunded" not in response["reply"].lower(), response
    print("PASS payment outage: return opened, refund not retried, escalation verified")


def main() -> None:
    check_product_advice()
    check_payment_outage_write()
    print("\nmock SDK compatibility checks passed")


if __name__ == "__main__":
    main()
