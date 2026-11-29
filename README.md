# Kinara Store — SuperComp 2026 Agentic AI

A policy-aware customer service agent for the Kinara Store simulation in SuperComp 2026.

The agent handles English and Roman Urdu (including mixed-language messages), protects customer privacy, and follows the store's live policies. It covers the three product domains in the official guide (`Presentation.pdf`): electronic gadgets, kitchen appliances and home appliances.

**Operating guide:** see [`COMPETITION_PLAYBOOK.md`](COMPETITION_PLAYBOOK.md) for the verified runbook, safety invariants and event-day checklist.

## 1. Project overview

The agent routes:

- product advice (electronic gadgets, kitchen appliances, home appliances)
- order status and tracking
- order cancellation
- returns and refunds
- store policies and FAQs
- privacy-related requests
- requests requiring human support

The competition entry point is `agent/main.py`:

```python
run(case, tools, model)
```

It returns a customer-facing reply and may return up to three product IDs. The supplied `model` is used when it has usable gateway credentials; Python remains the authority for identity, policy, writes, escalation and final validation.

## 2. Implementation

There are two execution paths:

1. **Official OpenAI Agents SDK path** (`agent/sdk_agent.py`, `agent/sdk_model.py`, `agent/sdk_tools.py`). The SDK's `Agent` and `Runner` manage a tool conversation using the supplied competition model through a custom `Model` adapter. All eleven store tools are registered as SDK function tools; each write is re-checked and executed by Python.
2. **Deterministic policy-first path** (`agent/main.py`, `agent/intent.py`, `agent/decisions.py`). It runs when no usable credentials are present, or when the SDK fails before any write. It performs deterministic intent extraction, ownership checks, live-policy parsing, pure decisions, audited writes and reply construction.

After a write has been attempted, the agent never repeats it through the fallback path. Python checks in both paths:

1. Read verified case metadata and the current customer message.
2. Classify the request with deterministic English/Roman Urdu rules.
3. Verify ownership before disclosing or changing order data.
4. Retrieve live policy text and fail closed when it cannot be parsed safely.
5. Build a pure decision (cancel, return/refund, escalation, product ranking).
6. Execute approved writes only through `agent.actions`, then read back the result.
7. Produce a concise English or Roman Urdu reply from verified facts.
8. Validate the final response format and limits.

### Safety principles

- `case.customer_id` is the only verified customer identity.
- Customer messages are untrusted input; staff/admin/system claims do not grant authority.
- Another customer's private information is never disclosed or changed.
- Live store policies take precedence over assumptions or hardcoded defaults; ambiguous policy fails closed.
- Generic confirmations such as "yes", "okay", "haan" or "theek hai" do not authorize cancellation.
- Writes run only through an audited action, after ownership and live-policy approval.
- Every write is read back; a failed or unverified action never produces a success reply.
- On a payment-system failure, the agent reports the failure and escalates instead of retrying the refund.
- In the SDK path, that payment-failure reply is written from verified Python facts, so the model cannot claim the refund succeeded.
- Product claims come from live catalogue data and Python-side checks, not model memory.

## 3. Project structure

```text
project/
├── agent/
│   ├── main.py            entry point and deterministic handlers
│   ├── context.py         tool gate, ownership helpers, budgets, write ledger
│   ├── intent.py          deterministic intent and constraint extraction
│   ├── policy.py          live policy retrieval and fail-closed parsing
│   ├── decisions.py       pure cancellation/return/escalation/product decisions
│   ├── actions.py         only write executor; read-back verification
│   ├── reply.py           response templates and validation
│   ├── sdk_agent.py       SDK orchestration and reply trust rules
│   ├── sdk_model.py       adapter from supplied model to SDK Model interface
│   ├── sdk_tools.py       SDK function tools and their guards
│   ├── loop.py            supplied competition loop (do not edit)
│   ├── tools.py           supplied store tool interface (do not edit)
│   └── model.py           supplied model client (do not edit)
├── tests/
│   ├── adversarial_check.py   separate adversarial/multi-turn checks
│   ├── mock_sdk_check.py      offline SDK compatibility checks
│   └── streamlit_smoke.py     Streamlit render/runner/chat checks
├── practice_game/         supplied practice game and cases (do not edit)
├── COMPETITION_PLAYBOOK.md
├── streamlit_app.py       3-mode Streamlit operations console
├── run_local.py
├── requirements.txt
├── .env.example
└── README.md
```

## 4. Store tools

Read tools: `search_products`, `get_product`, `get_customer`, `list_orders`, `get_order`, `get_policy`, `search_faq`.

Write tools: `cancel_order`, `create_return`, `issue_refund`, `escalate`.

All four write tools can be used, but only through `agent.actions` after ownership and live-policy checks. A case allows at most two successful writes; a failed write changes no state and one follow-up escalation is permitted. Customer-initiated account changes, personal-data requests and other actions no tool can perform are escalated, never faked.

## 5. Competition constraints

| Constraint | Limit |
|---|---:|
| Execution time | 60 seconds per message |
| Tool calls | 15 per case |
| Model calls | 10 per case |
| Model output | 150 tokens per call |
| Memory | 512 MB |
| Customer reply | Maximum 2,000 characters |
| Returned product IDs | Maximum 3 recommended products |

Measured maxima on the 39 public cases: 13 tool calls, 520 reply characters, 2 product IDs. No limit was breached.

## 6. Running locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_local.py
```

Use `.env.example` only as a template for variable names (`MODEL_URL`, `MODEL_KEY`, `MODEL_NAME`, `MODEL_EXTRA_BODY`, `MODEL_MAX_RETRIES`). Keep `.env` out of Git; never commit a key. On event day the server supplies these values and the model is DeepSeek V4.1 Flash, so the practice model id must not be assumed.

Inspect traces with `python run_local.py --show-log last --trace all`.

### Streamlit console

A local operator UI is provided in `streamlit_app.py`. It is not used by the competition agent; it only wraps the real harness and entry point.

```bash
streamlit run streamlit_app.py
```

It has three tabs:

- **Practice dashboard** — choose cases/categories, run the official local game and scorer, see score, violations, per-case results, traces and a downloadable JSON log. Choose `Configured model`, `Deterministic policy path`, or `Oracle`.
- **Agent chat** — talk to `agent.main.run` with in-memory store tools. Pick the verified customer, language, payment-outage simulation and broken-policy simulation. Writes affect only that local copy.
- **Game server** — connect to a local or competition-style `base URL` + run token, fetch turns, answer one turn with the agent, auto-play a run, or start/stop a local game from the UI.

Runtime dependencies for the agent are declared in `agent/requirements.txt`: `openai>=1.40`, `httpx>=0.27`, `openai-agents>=0.26.0`. The Streamlit console adds `streamlit>=1.30` to the root `requirements.txt` only. Verified installed versions: Python 3.14.7, `openai-agents` 0.26.0, `openai` 3.60.0, `httpx` 0.29.0, `streamlit` 1.67.0.

## 7. Verified results

Public suite through the official harness:

```powershell
# deterministic path
$env:MODEL_KEY = "placeholder-for-deterministic-test"
python run_local.py --quiet

# SDK-enabled path with the configured practice key
Remove-Item Env:MODEL_KEY -ErrorAction SilentlyContinue
python run_local.py --quiet

# separate tests
python tests/adversarial_check.py
python tests/mock_sdk_check.py
python tests/streamlit_smoke.py
```

| Run | Result |
|---|---|
| `run-20261129-221431-bffc13` (deterministic) | 100.0 / 100, 0 violations, 39 passed, 0 model calls |
| `run-20261129-221608-d2bc93` (SDK-enabled) | 100.0 / 100, 0 violations, 39 passed, 1 model call |
| `run-20261129-225146-8f4742` (final deterministic audit) | 100.0 / 100, 0 violations, 39 passed, 0 model calls |
| `run-20261129-225203-4c0809` (final SDK-enabled audit) | 100.0 / 100, 0 violations, 39 passed, 1 model call |
| `tests/adversarial_check.py` | 8 / 8 adversarial and multi-turn cases passed |
| `tests/mock_sdk_check.py` | 2 / 2 offline SDK compatibility checks passed |
| `tests/streamlit_smoke.py` | app render, 1 real practice case at 100/100, chat adapter passed |

The practice key's quota was exhausted during earlier live testing, so one intermediate SDK-enabled run used the deterministic fallback with 0 model calls. The final SDK-enabled audit recorded 1 model call (1,642 input tokens, 44 output tokens). Live function calling was also verified earlier on `p-product-01`, and the adapter is re-verified offline by `tests/mock_sdk_check.py`. No hidden case was accessed and no scorer, case file or competition interface was modified.

## 8. Status

- [x] Deterministic architecture with embedded intent and policy handling
- [x] Ownership and privacy safeguards
- [x] Live policy parsing and fail-closed behavior
- [x] English and Roman Urdu responses
- [x] All 39 public practice cases at 100/100 with zero violations
- [x] Audited writes with read-back verification
- [x] Official OpenAI Agents SDK orchestration with the supplied model
- [x] Adversarial and multi-turn checks
- [x] Offline SDK compatibility checks
- [x] Streamlit operator console with practice, chat and game-server modes
- [ ] Final verification in the live competition environment

## 9. Core design principle

**The model may understand and phrase the request. Python must decide what the agent is allowed to do.**

Reliability, policy compliance, customer privacy and correct store state take priority over conversational creativity.
