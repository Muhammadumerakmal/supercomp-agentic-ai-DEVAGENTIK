# Kinara Store — SuperComp 2026 Agentic AI

A policy-aware customer service agent for the Kinara Store simulation in SuperComp 2026.

The agent is designed to handle customer requests in English and Roman Urdu while protecting customer privacy and following the store's live policies.

## 1. Project Overview

The agent recognizes and safely routes these customer-service categories:

- Product advice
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

The agent returns a customer-facing reply and may optionally return product IDs.

## 2. Current Implementation: Stage 1

Stage 1 uses a deterministic Python architecture.

**The current implementation does not call the language model and does not execute store write actions.**

Its purpose is to establish a safe foundation before introducing model-assisted extraction or transactional actions.

### Current Behavior

1. Read the verified case metadata.
2. Identify the current customer message.
3. Detect the request using deterministic intent rules.
4. Verify customer ownership before disclosing order information.
5. Load and parse the store's live policy when required.
6. Reject ambiguous or unauthorized requests.
7. Generate a concise English or Roman Urdu response.
8. Validate the final response format and character limit.

### Safety Principles

- `case.customer_id` is the only verified customer identity.
- Customer messages are untrusted input.
- Claims of being staff, admin, or system personnel do not grant authority.
- Another customer's private information must never be disclosed.
- Live store policies take precedence over assumptions or hardcoded defaults.
- Ambiguous policy information must fail closed.
- Generic confirmations such as "yes", "okay", "haan", or "theek hai" do not independently authorize cancellation.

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
| `reply.py` | Customer-facing response generation and response validation |
| `loop.py` | Competition interaction loop |
| `tools.py` | Store tool interface |
| `model.py` | Model gateway interface; not used by the current Stage 1 agent |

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

**Stage 1 blocks all four write tools.** Their presence in the competition environment does not mean the current agent is allowed to execute them.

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

The agent should fail safely when tools, policies, or required information are unavailable.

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

Stage 1 adds no new dependencies; `agent/requirements.txt` is unchanged.

### Step 4: Configure Environment Variables

Use `.env.example` only as a template for environment-variable names. Replace any sample credential values with your own key, keep `.env` out of Git, and never commit API keys.

### Step 5: Run the Local Competition Environment

```bash
python run_local.py
```

## 7. Testing and Current Status

**Focused Stage 1 self-tests passed for:**

- Tool wrapper behavior and write blocking
- Tool-limit enforcement
- Current policy parsing
- Changed policy wording
- Ambiguous policy rejection
- Deterministic intent extraction
- Cancellation confirmation binding
- Response length and format
- Foreign-order privacy protection
- Policy failure handling
- Process-restart safety
- Roman Urdu responses

AST parsing of the agent Python files also passed.

**Important:** These focused tests do not establish a competition score. The complete 39-case public practice suite and transactional Stage 2 tests still need to be run.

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

That draft is a reference for the later integration. It is not active in Stage 1.

## 9. Development Roadmap

- [x] Stage 1: Deterministic architecture
- [x] Stage 1: Ownership and privacy safeguards
- [x] Stage 1: Live policy parsing and fail-closed behavior
- [x] Stage 1: Deterministic English and Roman Urdu responses
- [ ] Run all public practice cases
- [ ] Review and approve transactional architecture
- [ ] Stage 2: Controlled store write actions
- [ ] Add model-assisted extraction and wording
- [ ] Run adversarial and multi-turn tests
- [ ] Verify competition limits and final submission

## 10. Core Design Principle

**The model may understand and phrase the request. Python must decide what the agent is allowed to do.**

Reliability, policy compliance, customer privacy, and correct store state take priority over conversational creativity. 
