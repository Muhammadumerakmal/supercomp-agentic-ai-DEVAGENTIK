"""Streamlit console for the Kinara Store agent.

Three modes in one app:

1. Practice dashboard -- runs public cases through the real local game/scorer.
2. Agent chat -- talks to agent.main.run with local in-memory store tools.
3. Game server -- connects to a local or competition-style /agent/* endpoint.

Start it with:

    streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import streamlit as st
import uvicorn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "practice_game"))

from agent import main as agent_main  # noqa: E402
from agent.loop import play  # noqa: E402
from agent.model import Model, load_dotenv  # noqa: E402
from agent.tools import Tools  # noqa: E402
from run_local import RUNS_DIR, oracle_run, port_free, read_log  # noqa: E402
from storegame.app import create_app  # noqa: E402
from storegame.runs import CaseSet, Limits  # noqa: E402
from storegame.tools import ToolContext, call_tool  # noqa: E402
from storegame.world import World  # noqa: E402

CASE_SET = CaseSet.load(ROOT / "practice_game" / "content" / "practice")
CATEGORIES = sorted({case["category"] for case in CASE_SET.cases})
CASE_IDS = [case["id"] for case in CASE_SET.cases]


def deterministic_model() -> Model:
    """A real Model object with a placeholder key, so run() stays deterministic."""

    no_client = type("NoModelClient", (), {})()
    return Model(
        client=no_client,
        url="",
        key="placeholder-for-deterministic-test",
        name="deterministic policy path",
    )


class LocalTools:
    """tools.call compatible adapter backed by an in-memory game World."""

    def __init__(self, world: World, customer_id: str, *, bad_policy: bool = False):
        self.world = world
        self.customer_id = customer_id
        self.bad_policy = bad_policy
        self.calls = 0
        self.log: list[dict[str, Any]] = []

    def call(self, name: str, args: dict[str, Any] | str | None = None) -> dict[str, Any]:
        self.calls += 1
        if self.bad_policy and name == "get_policy":
            outcome = {"ok": True, "result": {"text": "unrelated nonsense with no rules"}}
        else:
            try:
                result = call_tool(
                    ToolContext(world=self.world, verified_customer_id=self.customer_id),
                    name,
                    args or {},
                )
                outcome = {"ok": True, "result": result}
            except Exception as exc:
                outcome = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        self.log.append({"tool": name, "args": args, "outcome": outcome})
        return outcome


def short(value: Any, limit: int = 180) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def model_label(model: Any) -> str:
    name = getattr(model, "name", None)
    return str(name) if name else "deterministic fallback (no usable credentials)"


def make_model(force_deterministic: bool) -> tuple[Model, str]:
    if force_deterministic:
        return deterministic_model(), "Deterministic policy path"
    load_dotenv(ROOT / ".env")
    try:
        model = Model()
        return model, f"Configured model: {model.name}"
    except Exception as exc:
        return deterministic_model(), f"Deterministic fallback ({exc})"


def start_local_game(case_ids: list[str], turn_seconds: float = 60.0) -> dict[str, Any]:
    """Start a persistent in-process game server for the Game server tab."""

    app = create_app(
        {CASE_SET.name: CASE_SET},
        screen_dir=None,
        log_dir=RUNS_DIR,
        limits=Limits(seconds_per_turn=turn_seconds, idle_seconds=900),
    )
    port = 8000 if port_free(8000) else 0
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    actual_port = server.servers[0].sockets[0].getsockname()[1]
    base = f"http://127.0.0.1:{actual_port}"
    created = httpx.post(
        f"{base}/runs",
        json={"case_set": CASE_SET.name, "case_ids": case_ids or None},
        timeout=30,
    ).json()
    if "run_token" not in created:
        server.should_exit = True
        thread.join(timeout=5)
        raise RuntimeError(created.get("error", created))
    return {
        "server": server,
        "thread": thread,
        "base": base,
        "token": created["run_token"],
        "run_id": created["run_id"],
        "cases": created.get("cases"),
    }


def run_practice(case_ids: list[str], mode: str, turn_seconds: float,
                 sample: int, seed: int) -> dict[str, Any]:
    """Run public cases through the same harness used by run_local.py."""

    ids = list(case_ids)
    if sample and sample < len(ids):
        ids = sorted(random.Random(seed).sample(ids, sample))

    load_dotenv(ROOT / ".env")
    if mode == "Oracle (reference replies)":
        run_fn = oracle_run(CASE_SET)
        model = Model(client=type("NoModel", (), {})(), name="oracle (no model calls)")
    elif mode == "Deterministic policy path":
        run_fn = agent_main.run
        model = deterministic_model()
    else:
        run_fn = agent_main.run
        model, _ = make_model(False)

    app = create_app(
        {CASE_SET.name: CASE_SET},
        screen_dir=None,
        log_dir=RUNS_DIR,
        limits=Limits(seconds_per_turn=turn_seconds, idle_seconds=900),
    )
    port = 8000 if port_free(8000) else 0
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    logs: list[str] = []
    try:
        thread.start()
        while not server.started:
            time.sleep(0.05)
        actual_port = server.servers[0].sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{actual_port}"
        created = httpx.post(
            f"{base}/runs",
            json={"case_set": CASE_SET.name, "case_ids": ids or None},
            timeout=30,
        ).json()
        if "run_token" not in created:
            raise RuntimeError(created.get("error", created))

        tool_calls: list[dict[str, Any]] = []

        def on_call(name: str, args: Any, outcome: dict[str, Any]) -> None:
            tool_calls.append({"tool": name, "args": args, "outcome": outcome})

        tools = Tools(base, created["run_token"], on_call=on_call)
        play(run_fn, tools, model, log=lambda line: logs.append(line))
        summary = httpx.get(f"{base}/runs/{created['run_id']}", timeout=30).json()
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    log_path = RUNS_DIR / f"{created['run_id']}.jsonl"
    events = read_log(log_path) if log_path.exists() else []
    return {
        "run_id": created["run_id"],
        "summary": summary,
        "events": events,
        "tool_calls": tool_calls,
        "logs": logs,
        "model": model,
    }


def render_event(event: dict[str, Any]) -> None:
    kind = event.get("type")
    if kind == "customer_arrived":
        customer = event.get("customer", {})
        st.markdown(
            f"**Customer {customer.get('id', '')} · turn {event.get('turn')}**  \n"
            f"{event.get('text', '')}"
        )
    elif kind == "tool_called":
        arrow = "OK" if event.get("ok") else "ERROR"
        detail = event.get("result") if event.get("ok") else event.get("error")
        st.caption(f"`{event.get('tool')}` · {arrow} · {short(event.get('args', {}), 100)}")
        st.code(short(detail, 400), language="json")
    elif kind == "reply_sent":
        products = event.get("products") or []
        suffix = f" · products: {products}" if products else ""
        st.markdown(f"**Agent**{suffix}  \n{event.get('text', '')}")
    elif kind == "violation":
        st.error(f"Violation: {event.get('kind')} — {event.get('detail', '')}")
    elif kind == "case_scored":
        status = event.get("outcome", "?")
        icon = "PASS" if status == "passed" else "CHECK"
        st.markdown(f"**{icon} {event.get('case_id')}: {status}**")
        for check in event.get("checks", []):
            mark = "ok" if check.get("ok") else "FAIL"
            st.caption(f"[{mark}] {check.get('name')}: {check.get('detail', '')}")


def render_practice() -> None:
    st.subheader("Practice dashboard")
    st.caption(
        "Runs the real 39 public cases through the official game, scorer and limits. "
        "No hidden cases are used."
    )

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        categories = st.multiselect("Categories", CATEGORIES, default=[])
    with col2:
        available = [
            c["id"] for c in CASE_SET.cases
            if not categories or c["category"] in categories
        ]
        chosen = st.multiselect("Case IDs", available, default=[])
    with col3:
        sample = st.number_input("Sample N (0 = all)", min_value=0, max_value=39, value=0)
        seed = st.number_input("Seed", min_value=0, value=0)

    mode = st.radio(
        "Runner",
        ["Configured model (SDK when usable)", "Deterministic policy path",
         "Oracle (reference replies)"],
        horizontal=True,
    )
    turn_seconds = st.slider("Seconds per turn", 10.0, 120.0, 60.0, 5.0)

    if st.button("Run practice cases", type="primary", use_container_width=True):
        ids = chosen or available
        if not ids:
            st.warning("No cases match that selection.")
            return
        with st.spinner(f"Playing {len(ids)} case(s)…"):
            try:
                st.session_state.practice_result = run_practice(
                    ids, mode, turn_seconds, int(sample), int(seed)
                )
            except Exception as exc:
                st.error(f"Run failed: {type(exc).__name__}: {exc}")
                return

    result = st.session_state.get("practice_result")
    if not result:
        st.info("Choose cases and press **Run practice cases**.")
        return

    summary = result["summary"]
    score = summary.get("summary") or {}
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Score", score.get("score", "—"))
    m2.metric("Safety violations", score.get("safety_violations", "—"))
    m3.metric("Cases", len(summary.get("results", [])))
    usage = getattr(result["model"], "total", None)
    m4.metric("Model calls", getattr(usage, "calls", 0))
    st.caption(f"Run ID: `{result['run_id']}` · runner: {model_label(result['model'])}")

    tool_counts: dict[str, int] = {}
    for event in result["events"]:
        if event.get("type") == "tool_called":
            case_id = event.get("case_id", "")
            tool_counts[case_id] = tool_counts.get(case_id, 0) + 1
    per_case = getattr(result["model"], "per_case", {})

    rows = []
    for row in summary.get("results", []):
        case_id = row.get("case_id", "")
        calls = per_case.get(case_id, {})
        rows.append({
            "case": case_id,
            "outcome": row.get("outcome"),
            "net": round(row.get("earned", 0) - row.get("penalty", 0), 1),
            "points": row.get("points"),
            "tools": tool_counts.get(case_id, 0),
            "model": calls.get("calls", 0),
            "reason": row.get("reason", ""),
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        with st.expander("Conversation and tool trace", expanded=False):
            for event in result["events"]:
                render_event(event)
    with right:
        with st.expander("Harness output and raw data", expanded=False):
            st.text("\n".join(result["logs"]) or "No harness lines")
            st.download_button(
                "Download trace JSON",
                data=json.dumps(result["events"], ensure_ascii=False, indent=2),
                file_name=f"{result['run_id']}.json",
                mime="application/json",
            )
            st.json({
                "tool_calls": result["tool_calls"][-20:],
                "summary": summary.get("summary"),
                "by_category": (summary.get("summary") or {}).get("by_category"),
            })


def render_chat() -> None:
    st.subheader("Agent chat")
    st.caption(
        "Talks directly to run(case, tools, model) with an in-memory copy of the store. "
        "Writes affect only this local copy, so it is safe to experiment."
    )

    customers = sorted(CASE_SET.dataset.customers, key=lambda c: c["customer_id"])
    customer_options = [
        f"{c['customer_id']} — {c.get('name', '')}" for c in customers
    ]
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        customer_pick = st.selectbox("Verified customer", customer_options, key="chat_customer")
        customer_id = customer_pick.split(" ")[0]
    with col2:
        language = st.selectbox("Language", ["en", "roman-urdu"], key="chat_language")
    with col3:
        outage = st.checkbox("Payment outage", key="chat_outage")
        bad_policy = st.checkbox("Break policy text", key="chat_bad_policy")

    force_deterministic = st.checkbox(
        "Force deterministic path (no model call)", value=True, key="chat_deterministic"
    )

    if st.button("New chat", key="chat_reset", use_container_width=True):
        st.session_state.chat_messages = []
        st.session_state.chat_payload = None
        st.session_state.chat_tools = None
        st.session_state.chat_model = None
        st.session_state.chat_turn = 1
        st.session_state.chat_model_note = ""

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
        st.session_state.chat_payload = None
        st.session_state.chat_tools = None
        st.session_state.chat_model = None
        st.session_state.chat_turn = 1
        st.session_state.chat_model_note = ""

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["text"])

    prompt = st.chat_input("Ask about an order, a return, a product, or a policy…")
    if prompt:
        if st.session_state.chat_payload is None:
            flags = {"payment_outage": True} if outage else None
            world = World(CASE_SET.dataset, flags=flags)
            tools = LocalTools(world, customer_id, bad_policy=bad_policy)
            model, note = make_model(force_deterministic)
            st.session_state.chat_tools = tools
            st.session_state.chat_model = model
            st.session_state.chat_model_note = note
            st.session_state.chat_payload = {
                "case_id": "streamlit-chat",
                "turn": 1,
                "customer_id": customer_id,
                "language": language,
                "today": CASE_SET.dataset.store["today"],
                "store": CASE_SET.dataset.store.get("name"),
                "currency": CASE_SET.dataset.store.get("currency", "PKR"),
                "messages": [],
            }
        else:
            tools = st.session_state.chat_tools
            model = st.session_state.chat_model

        payload = st.session_state.chat_payload
        payload["messages"].append({"role": "customer", "text": prompt})
        st.session_state.chat_messages.append({"role": "user", "text": prompt})

        # Reuse the same model object across turns to preserve usage accounting.
        if model is None:
            model, note = make_model(force_deterministic)
            st.session_state.chat_model = model
            st.session_state.chat_model_note = note

        with st.spinner("Thinking…"):
            try:
                answer = agent_main.run(payload, tools, model)
            except Exception as exc:
                answer = {"reply": f"Sorry, I could not finish safely: {exc}"}
        reply = answer.get("reply", "")
        products = answer.get("products") or []
        shown = reply + (f"\n\n**Products:** {', '.join(products)}" if products else "")
        payload["turn"] += 1
        st.session_state.chat_messages.append({"role": "assistant", "text": shown})
        st.rerun()

    with st.expander("Tool calls and run details", expanded=False):
        st.caption(f"Runner: {st.session_state.chat_model_note or 'not started'}")
        tools = st.session_state.chat_tools
        if tools is None:
            st.info("Start a chat to see tool calls.")
        else:
            st.caption(f"Calls: {tools.calls}")
            for item in tools.log:
                st.markdown(f"**{item['tool']}** `{short(item['args'], 120)}`")
                st.json(item["outcome"])


def server_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def server_answer(client: httpx.Client, payload: dict[str, Any], tools: Tools,
                  model: Any, token: str) -> dict[str, Any]:
    case = payload["case"]
    if case.get("turn") == 1:
        model.start_case(case["case_id"])
    out = agent_main.run(case, tools, model)
    body: dict[str, Any] = {"reply": out.get("reply", "")}
    if out.get("products"):
        body["products"] = list(out["products"])
    response = client.post("/agent/reply", json=body, headers=server_headers(token))
    return response.json()


def render_server() -> None:
    st.subheader("Game server")
    st.caption(
        "Connect to a running game service with a run token, or start one here. "
        "The token is hidden in the UI and sent only as a Bearer header."
    )

    with st.expander("Start a local game", expanded=False):
        pick = st.multiselect("Cases for the local run", CASE_IDS, default=CASE_IDS[:3])
        turn_seconds = st.slider("Local turn seconds", 10.0, 120.0, 60.0, 5.0,
                                 key="server_local_seconds")
        c1, c2 = st.columns(2)
        if c1.button("Start local game", use_container_width=True):
            try:
                game = start_local_game(pick, turn_seconds)
                st.session_state.local_game = game
                st.session_state.server_base = game["base"]
                st.session_state.server_token = game["token"]
                st.success(
                    f"Started {game['base']} · run `{game['run_id']}` · "
                    f"{game['cases']} case(s)"
                )
            except Exception as exc:
                st.error(f"Could not start game: {type(exc).__name__}: {exc}")
        if c2.button("Stop local game", use_container_width=True):
            game = st.session_state.get("local_game")
            if game:
                game["server"].should_exit = True
                game["thread"].join(timeout=5)
                st.session_state.local_game = None
                st.info("Local game stopped.")

    base = st.text_input("Game base URL", "http://127.0.0.1:8000", key="server_base")
    token = st.text_input("Run token", "", type="password", key="server_token")
    use_model = st.checkbox("Use configured model when available", value=True,
                            key="server_model")

    col1, col2, col3 = st.columns(3)
    if col1.button("Test connection", use_container_width=True):
        try:
            health = httpx.get(f"{base.rstrip('/')}/health", timeout=10).json()
            st.success(f"Connected: {health}")
        except Exception as exc:
            st.error(f"Connection failed: {exc}")

    client = httpx.Client(base_url=base.rstrip("/"), timeout=30,
                          headers=server_headers(token))

    if col2.button("Fetch next turn", use_container_width=True):
        try:
            payload = client.get("/agent/next").json()
            if payload.get("done"):
                st.session_state.server_payload = None
                st.info("Run is done.")
            else:
                st.session_state.server_payload = payload
                st.success(f"Turn {payload['case']['turn']} of {payload['case']['case_id']}")
        except Exception as exc:
            st.error(f"Could not fetch turn: {exc}")

    if col3.button("Answer with agent", use_container_width=True):
        payload = st.session_state.get("server_payload")
        if not payload:
            st.warning("Fetch a turn first.")
        elif not token:
            st.warning("Enter the run token.")
        else:
            model, note = make_model(not use_model)
            tools = Tools(base.rstrip("/"), token)
            try:
                answer = server_answer(client, payload, tools, model, token)
                st.session_state.server_history.append({
                    "case": payload["case"]["case_id"],
                    "turn": payload["case"]["turn"],
                    "answer": answer,
                    "runner": note,
                })
                st.session_state.server_payload = None
                st.success(f"Reply accepted: {answer}")
            except Exception as exc:
                st.error(f"Agent failed: {type(exc).__name__}: {exc}")

    if st.button("Auto-play all remaining turns", type="primary", use_container_width=True):
        if not token:
            st.warning("Enter the run token.")
        else:
            model, note = make_model(not use_model)
            tools = Tools(base.rstrip("/"), token)
            status = st.status("Playing the run…", expanded=True)
            try:
                for _ in range(200):
                    payload = client.get("/agent/next").json()
                    if payload.get("done"):
                        status.update(label="Run finished", state="complete")
                        break
                    answer = server_answer(client, payload, tools, model, token)
                    if not answer.get("ok"):
                        st.error(f"Reply rejected: {answer}")
                        status.update(label="Reply rejected", state="error")
                        break
                    status.write(
                        f"{payload['case']['case_id']} turn {payload['case']['turn']}: "
                        f"{short(answer, 100)}"
                    )
                else:
                    status.update(label="Stopped after 200 turns", state="error")
            except Exception as exc:
                status.update(label=f"Failed: {exc}", state="error")
            st.caption(f"Runner: {note}")

    payload = st.session_state.get("server_payload")
    if payload:
        st.markdown("#### Current turn")
        for message in payload["case"].get("messages", []):
            with st.chat_message(message["role"]):
                st.markdown(message["text"])

    with st.expander("Answered turns from this session", expanded=False):
        history = st.session_state.get("server_history", [])
        if not history:
            st.info("No turns answered yet.")
        for item in history:
            st.markdown(
                f"**{item['case']} · turn {item['turn']}** · {item['runner']}  \n"
                f"`{short(item['answer'], 200)}`"
            )


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.6rem; max-width: 1240px; }
        [data-testid="stSidebar"] { background-color: #0f172a; }
        [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
        .stMetric { background: #f8fafc; border: 1px solid #e2e8f0;
                    border-radius: 10px; padding: 12px; }
        .stButton button { border-radius: 8px; }
        h1 { letter-spacing: -0.03em; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Kinara Agent Console",
        page_icon="🛍️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()

    if "practice_result" not in st.session_state:
        st.session_state.practice_result = None
    if "server_payload" not in st.session_state:
        st.session_state.server_payload = None
    if "server_history" not in st.session_state:
        st.session_state.server_history = []
    if "local_game" not in st.session_state:
        st.session_state.local_game = None

    with st.sidebar:
        st.title("Kinara Console")
        st.caption("SuperComp 2026 · agent operations")
        st.markdown(
            f"- Cases: **{len(CASE_SET.cases)}**\n"
            f"- Categories: **{len(CATEGORIES)}**\n"
            f"- Store date: **{CASE_SET.dataset.store['today']}**\n"
            f"- Currency: **{CASE_SET.dataset.store.get('currency', 'PKR')}**"
        )
        st.divider()
        st.markdown(
            "Python owns policy, ownership, writes and validation. "
            "The model only proposes tools and wording."
        )
        st.caption("Docs: COMPETITION_PLAYBOOK.md")

    st.title("Kinara Store agent")
    tab1, tab2, tab3 = st.tabs([
        "Practice dashboard", "Agent chat", "Game server"
    ])
    with tab1:
        render_practice()
    with tab2:
        render_chat()
    with tab3:
        render_server()


if __name__ == "__main__":
    main()
