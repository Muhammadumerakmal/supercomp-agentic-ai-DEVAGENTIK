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
│   └── mock_sdk_check.py      offline SDK compatibility checks
├── practice_game/         supplied practice game and cases (do not edit)
├── COMPETITION_PLAYBOOK.md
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

Runtime dependencies are declared in `agent/requirements.txt`: `openai>=1.40`, `httpx>=0.27`, `openai-agents>=0.26.0`. Verified installed versions: Python 3.14.7, `openai-agents` 0.26.0, `openai` 3.60.0, `httpx` 0.29.0.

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
```

| Run | Result |
|---|---|
| `run-20261129-221431-bffc13` (deterministic) | 100.0 / 100, 0 violations, 39 passed, 0 model calls |
| `run-20261129-221608-d2bc93` (SDK-enabled) | 100.0 / 100, 0 violations, 39 passed, 1 model call |
| `run-20261129-222056-44cd82` (final deterministic audit) | 100.0 / 100, 0 violations, 39 passed, 0 model calls |
| `run-20261129-222115-4d8392` (final SDK-enabled audit) | 100.0 / 100, 0 violations, 39 passed, 0 model calls |
| `tests/adversarial_check.py` | 8 / 8 adversarial and multi-turn cases passed |
| `tests/mock_sdk_check.py` | 2 / 2 offline SDK compatibility checks passed |

The practice key's quota was exhausted after earlier live testing. The earlier SDK-enabled full run recorded 1 model call; the final audit run recorded 0 because the quota was still exhausted, so it used the deterministic fallback. Live function calling was verified earlier on `p-product-01`, and the adapter is re-verified offline by `tests/mock_sdk_check.py`. No hidden case was accessed and no scorer, case file or competition interface was modified.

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
- [ ] Final verification in the live competition environment

## 9. Core design principle

**The model may understand and phrase the request. Python must decide what the agent is allowed to do.**

Reliability, policy compliance, customer privacy and correct store state take priority over conversational creativity.
