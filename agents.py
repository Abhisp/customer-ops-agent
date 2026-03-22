"""
agents.py — Defines the three specialist agents and the router.

Architecture:
  User query → Router → OrderAgent | RefundAgent | EscalationAgent
                                          ↓
                                    Final response

Each specialist agent is a Claude model bound to a subset of tools and
given a focused system prompt. The router decides which agent to call
based on a lightweight classification step.
"""

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage

from tools import check_order_status, escalate_to_human, process_refund

# ---------------------------------------------------------------------------
# Shared model — all agents use the same underlying LLM
# ---------------------------------------------------------------------------

MODEL = "claude-haiku-4-5-20251001"


def _make_llm(temperature: float = 0) -> ChatAnthropic:
    """Return a ChatAnthropic instance (reads ANTHROPIC_API_KEY from env)."""
    return ChatAnthropic(model=MODEL, temperature=temperature)


# ---------------------------------------------------------------------------
# Specialist agents
# ---------------------------------------------------------------------------

# Each agent = an LLM bound to its relevant tool(s) + a system prompt.
# bind_tools() tells the model which tools are available so it can emit
# tool-call messages when it wants to use them.

ORDER_SYSTEM = SystemMessage(
    content=(
        "You are the Order Status agent for a customer support team. "
        "Your only job is to look up order statuses and answer questions "
        "about shipping, delivery, and order details. "
        "Use the check_order_status tool whenever the customer provides "
        "an order ID. Be concise and friendly."
    )
)

REFUND_SYSTEM = SystemMessage(
    content=(
        "You are the Refunds agent for a customer support team. "
        "Your job is to process refund requests. "
        "Always confirm the order ID and reason before calling process_refund. "
        "If the refund is not eligible, explain why politely. "
        "Be empathetic — customers requesting refunds are often frustrated."
    )
)

ESCALATION_SYSTEM = SystemMessage(
    content=(
        "You are the Escalation agent for a customer support team. "
        "Your job is to handle sensitive, complex, or high-stakes issues "
        "that need a human agent. "
        "Summarise the issue clearly before calling escalate_to_human, "
        "so the human agent has full context when they pick up the ticket. "
        "Reassure the customer that they will be contacted soon."
    )
)

ROUTER_SYSTEM = """You are a customer support router.
Classify the customer's message into exactly one category:

- "order"      — questions about order status, tracking, delivery
- "refund"     — requests to return items or get money back
- "escalation" — complaints, legal threats, safety issues, or anything
                  that doesn't fit the above two categories

Reply with ONLY one of these words: order, refund, escalation"""


def build_order_agent() -> ChatAnthropic:
    """Order-status specialist — only has access to check_order_status."""
    return _make_llm().bind_tools([check_order_status])


def build_refund_agent() -> ChatAnthropic:
    """Refund specialist — only has access to process_refund."""
    return _make_llm().bind_tools([process_refund])


def build_escalation_agent() -> ChatAnthropic:
    """Escalation specialist — only has access to escalate_to_human."""
    return _make_llm().bind_tools([escalate_to_human])


def build_router() -> ChatAnthropic:
    """Lightweight router — no tools, just classifies intent."""
    return _make_llm(temperature=0)


# Export the system prompts so graph.py can prepend them
SYSTEM_PROMPTS = {
    "order": ORDER_SYSTEM,
    "refund": REFUND_SYSTEM,
    "escalation": ESCALATION_SYSTEM,
}
