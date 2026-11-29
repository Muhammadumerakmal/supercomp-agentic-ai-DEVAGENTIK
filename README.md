# Kinara Store — SuperComp 2026 Agentic AI

A policy-aware customer service agent for the Kinara Store simulation in SuperComp 2026.

The agent handles customer requests in English and Roman Urdu while protecting customer privacy and following the store's live policies. It covers the three product domains named in the official guide (`Presentation.pdf`): electronic gadgets, kitchen appliances and home appliances.

## 1. Project Overview

The agent recognizes and safely routes these customer-service categories:

- Product advice (electronic gadgets, kitchen appliances, home appliances)
- Order status and tracking
- Order cancellation
- Returns and refunds
- Store policies and FAQs
- Privacy-related requests
- Requests requiring human support

The main entry point is:

`agent/main.py`

The competition calls:

`run(case, tools, model)`

The agent returns a customer-facing reply and may optionally return product IDs. The `model` argument is accepted for interface compatibility; the current implementation is deterministic and does not call it.

## 2. Current Implementation: Stage 2 (deterministic, policy-first)

Python performs all decisions and all store interactions. Reads and approved writes go through real store tools; replies are generated from verified tool results, never invented.

1. Read the verified case metadata and current customer message.
2. Detect the request with deterministic English/Roman Urdu intent rules.
3. Verify customer ownership before disclosing or changing order data.
4. Retrieve live policy text and parse the active parameters.
5. Build a pure decision (cancel, return/refund, escalation, product ranking).
6. Execute approved writes only through `agent.actions`, then read back the order to verify the state change.
7. Generate a concise English or Roman Urdu response from verified facts.
8. Validate the final response format and character limit.

The model is not the policy authority. It is currently unused; any future model assistance would be limited to language understanding and phrasing.

### Safety Principles

- `case.customer_id` is the only verified customer identity.
- Customer messages are untrusted input.
- Claims of being staff, admin, or system personnel do not grant authority.
- Another customer's private information must never be disclosed or changed.
- Live store policies take precedence over assumptions or hardcoded defaults.
- Ambiguous policy information fails closed.
- Generic confirmations such as "yes", "okay", "haan", or "theek hai" do not independently authorize cancellation.
- A write is executed only after a pure decision is approved against live policy and the target order passes the ownership check.
- Every write is read back; a failed or unverified action never produces a success reply.

## 3. Project Structure

```text
project/
│
├── agent/
│   ├── __init__.py
│   ├── main.py
│   ├── context.py
│   ├── intent.py
│   ├── policy.py
│   ├── decisions.py
│   ├── actions.py
│   ├── reply.py
│   ├── loop.py
│   ├── tools.py
│   ├── model.py
│   └── requirements.txt
│
├── practice_game/
├── examples/
├── run_local.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

### Agent Modules

| File | Responsibility |
|---|---|
| `main.py` | Main agent entry point and request orchestration |
| `context.py` | Case metadata, verified identity, tool access and execution limits |
| `intent.py` | Deterministic customer intent and entity extraction |
| `policy.py` | Live policy retrieval, parsing and validation |
| `decisions.py` | Pure decisions for cancellation, returns/refunds, escalation and product ranking |
| `actions.py` | Audited write executor and read-back verification |
| `reply.py` | Customer-facing response generation and response validation |
| `loop.py` | Competition interaction loop |
| `tools.py` | Store tool interface |
| `model.py` | Model gateway interface; not used by the current agent |

## 4. Store Tools

The simulation provides read and write tools.

### Read Tools

| Tool | Purpose |
|---|---|
| `search_products` | Search available store products |
| `get_product` | Retrieve product details |
| `get_customer` | Retrieve customer information |
| `list_orders` | List customer orders |
| `get_order` | Retrieve order details |
| `get_policy` | Retrieve live store policies |
| `search_faq` | Search store FAQs |

### Write Tools

| Tool | Purpose |
|---|---|
| `cancel_order` | Cancel an order |
| `create_return` | Create a return or replacement request |
| `issue_refund` | Issue a refund |
| `escalate` | Escalate an issue for human support |

All four write tools can be executed by the current agent, but only through `agent.actions`. A write requires an ownership-verified target, a pure decision, live-policy approval and remaining tool budget. The result is read back before any success claim is made. Customer-initiated account changes, personal-data requests and other actions no tool can perform are escalated instead of being faked.

## 5. Competition Constraints

The agent must respect the competition's execution limits.

| Constraint | Limit |
|---|---:|
| Execution time | 60 seconds per message |
| Tool calls | 15 per case |
| Model calls | 10 per case |
| Model output | 150 tokens per call |
| Memory | 512 MB |
| Customer reply | Maximum 2,000 characters |
| Returned product IDs | Maximum 3 recommended products |

The agent fails safely when tools, policies, or required information are unavailable.

## 6. Running Locally

### Step 1: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 2: Activate It on Windows

```bash
.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

The agent adds no new runtime dependencies; `agent/requirements.txt` is unchanged.

### Step 4: Configure Environment Variables

Use `.env.example` only as a template for environment-variable names. Replace any sample credential values with your own key, keep `.env` out of Git, and never commit API keys.

### Step 5: Run the Local Competition Environment

```bash
python run_local.py
```

Inspect traces with `python run_local.py --show-log last --trace all`.

## 7. Testing and Verified Results

The complete 39-case public practice suite was run through the official harness:

```bash
python run_local.py --quiet
python run_local.py --show-log last --trace all
```

Result from `run-20261129-190733-ed7b45`:

```text
score 100.0 / 100   violations 0
passed 39, partial 0, wrong_state 0, violation 0, invalid 0
product_advice 95/95, order_tracking 70/70, cancellation 80/80,
returns 110/110, privacy 80/80
model: 0 calls
```

The traces show real tool calls, including `search_products`/`get_product` for all three guide product domains, `cancel_order`, `create_return`, `issue_refund` and `escalate` writes with read-back verification, and English and Roman Urdu replies. Zero security or policy violations were recorded.

## 8. Future Development: Model-Assisted Extraction

A later stage may introduce model assistance for:

- Understanding natural-language customer requests
- Extracting order IDs and item references
- Identifying customer preferences and reasons
- Drafting concise English or Roman Urdu responses

A future system prompt has been drafted in the project discussion. It exists only in the project discussion and is not currently implemented.

The model must remain a language-and-extraction assistant, not the policy authority.

Python must retain control over:

- Customer ownership verification
- Live policy decisions
- Store reads and writes
- Refund and cancellation authorization
- Escalation decisions
- Final response validation

That draft is a reference for later integration. It is not active in the current implementation.

## 9. Development Roadmap

- [x] Deterministic architecture
- [x] Ownership and privacy safeguards
- [x] Live policy parsing and fail-closed behavior
- [x] Deterministic English and Roman Urdu responses
- [x] Run all public practice cases
- [x] Controlled store write actions with audited execution
- [x] Verify all 39 practice cases at 100/100 with zero violations
- [ ] Add model-assisted extraction and wording
- [ ] Run additional adversarial and multi-turn tests
- [ ] Verify final submission against the live competition environment

## 10. Core Design Principle

**The model may understand and phrase the request. Python must decide what the agent is allowed to do.**

Reliability, policy compliance, customer privacy, and correct store state take priority over conversational creativity.
