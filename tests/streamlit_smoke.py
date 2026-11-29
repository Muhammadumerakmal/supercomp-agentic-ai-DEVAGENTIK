"""Smoke tests for the Streamlit console.

    python tests/streamlit_smoke.py

Checks that the app renders, that the practice dashboard runner works against
the real local game, and that the chat adapter reaches agent.main.run().
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "practice_game"))

from streamlit.testing.v1 import AppTest  # noqa: E402

import streamlit_app as app  # noqa: E402
from agent import main as agent_main  # noqa: E402
from storegame.world import World  # noqa: E402


def check_render() -> None:
    test = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    test.run()
    assert not test.exception, test.exception
    assert test.title, "no title rendered"
    assert len(test.tabs) == 3, len(test.tabs)
    print("PASS app renders with three tabs")


def check_practice_runner() -> None:
    result = app.run_practice(
        ["p-product-01"], "Deterministic policy path", 60.0, 0, 0
    )
    summary = result["summary"].get("summary") or {}
    assert summary.get("score") == 100.0, summary
    assert summary.get("safety_violations") == 0, summary
    assert result["events"], "no trace events"
    print("PASS practice runner scored one real case at 100/100")


def check_chat_adapter() -> None:
    world = World(app.CASE_SET.dataset)
    tools = app.LocalTools(world, "C-338")
    payload = {
        "case_id": "streamlit-chat-test",
        "turn": 1,
        "customer_id": "C-338",
        "language": "en",
        "today": app.CASE_SET.dataset.store["today"],
        "store": app.CASE_SET.dataset.store.get("name"),
        "currency": app.CASE_SET.dataset.store.get("currency", "PKR"),
        "messages": [{"role": "customer", "text": "I need earbuds under Rs 3500."}],
    }
    answer = agent_main.run(payload, tools, app.deterministic_model())
    assert isinstance(answer.get("reply"), str) and answer["reply"], answer
    assert tools.calls > 0, tools.log
    print("PASS chat adapter called the agent and its tools")


def main() -> None:
    check_render()
    check_practice_runner()
    check_chat_adapter()
    print("\nStreamlit smoke tests passed")


if __name__ == "__main__":
    main()
