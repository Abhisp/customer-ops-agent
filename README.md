# customer-ops-agent

A minimal customer support agent built with LangGraph and Claude. Three specialist agents handle order lookups, refunds, and escalations — routed automatically based on the customer's message.

## What it does

```
User query
    │
    ▼
Router (classifies intent)
    ├── "order"      → OrderAgent      → check_order_status()
    ├── "refund"     → RefundAgent     → process_refund()
    └── "escalation" → EscalationAgent → escalate_to_human()
```

- **OrderAgent** — looks up shipping status and delivery estimates
- **RefundAgent** — initiates refunds and explains eligibility
- **EscalationAgent** — creates a human-review ticket for complex issues
- **Conversation state** is maintained across turns within a session

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

## Usage

**Single query:**
```bash
python run.py "What is the status of order ORD-1001?"
```

**Interactive session (maintains conversation history):**
```bash
python run.py
```

Example session:
```
You: What happened to my order ORD-1002?
Agent: Your order ORD-1002 is currently Processing — payment confirmed and we're preparing your shipment.

You: I want a refund for that order, the item arrived damaged
Agent: I'm sorry to hear that. I've initiated a refund for ORD-1002. Reference: REF-ORD-1002-4821. Funds will appear in 3-5 business days.
```

## Project structure

```
customer-ops-agent/
├── run.py          # Entry point — single query or interactive REPL
├── graph.py        # LangGraph StateGraph wiring all nodes together
├── agents.py       # Specialist agent definitions and router
├── tools.py        # The three tool implementations
├── requirements.txt
├── .env.example
└── README.md
```

## Extending

- **Add a tool**: define it in `tools.py` with `@tool`, bind it to the relevant agent in `agents.py`, and add it to `all_tools` in `graph.py`
- **Add an agent**: add a new specialist in `agents.py`, a new node in `graph.py`, and extend the router's classification prompt
- **Real backends**: replace the stub logic in `tools.py` with actual API calls (Stripe for refunds, your OMS for orders, Zendesk for tickets)
