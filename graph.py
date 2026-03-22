"""
graph.py — Builds the LangGraph StateGraph that wires everything together.

Flow:
  [START] → router_node
               ├─ "order"      → order_node      → tool_node → [END]
               ├─ "refund"     → refund_node     → tool_node → [END]
               └─ "escalation" → escalation_node → tool_node → [END]

State carries the full conversation history (list of messages) so the
agent remembers what has been said across multiple turns.
"""

from typing import Annotated, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from agents import (
    ROUTER_SYSTEM,
    SYSTEM_PROMPTS,
    build_escalation_agent,
    build_order_agent,
    build_refund_agent,
    build_router,
)
from tools import check_order_status, escalate_to_human, process_refund


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------

class SupportState(TypedDict):
    """
    The shared state passed between every node in the graph.

    messages: full conversation history.
              add_messages is a reducer that appends new messages rather
              than replacing the list, so history accumulates correctly.
    route:    which specialist agent was chosen by the router.
    """
    messages: Annotated[list[BaseMessage], add_messages]
    route: str


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------

def router_node(state: SupportState) -> dict:
    """
    Classify the latest user message and store the chosen route.
    This node does NOT produce a user-visible response.
    """
    router_llm = build_router()

    # Only send the latest human message to the router for classification
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    if last_human is None:
        return {"route": "escalation"}  # safe fallback

    response = router_llm.invoke(
        [SystemMessage(content=ROUTER_SYSTEM), last_human]
    )

    # Normalise the response — model might add whitespace or punctuation
    raw = response.content.strip().lower().split()[0].rstrip(".,!")
    route = raw if raw in ("order", "refund", "escalation") else "escalation"

    return {"route": route}


def _specialist_node(agent, system_prompt: SystemMessage):
    """
    Factory that returns a node function for a specialist agent.

    Prepends the agent's system prompt to the conversation history so the
    model knows its role, then invokes it with the full message history.
    """
    def node(state: SupportState) -> dict:
        # Build the message list: system prompt first, then history
        messages = [system_prompt] + state["messages"]
        response = agent.invoke(messages)
        return {"messages": [response]}

    return node


def routing_decision(state: SupportState) -> Literal["order_node", "refund_node", "escalation_node"]:
    """
    Conditional edge: read state["route"] and return the next node name.
    """
    mapping = {
        "order": "order_node",
        "refund": "refund_node",
        "escalation": "escalation_node",
    }
    return mapping.get(state["route"], "escalation_node")


def should_continue(state: SupportState) -> Literal["tools", END]:
    """
    After a specialist node runs, check whether it emitted any tool calls.
    If yes, send to the tool executor; if no, we're done.
    """
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    return END


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """
    Assemble and compile the full support agent graph.

    Returns a compiled LangGraph that can be invoked with:
        graph.invoke({"messages": [HumanMessage(content="...")]})
    """

    # Pre-build the specialist agents once (avoids rebuilding per call)
    order_agent = build_order_agent()
    refund_agent = build_refund_agent()
    escalation_agent = build_escalation_agent()

    # ToolNode handles executing whatever tool the agent called
    all_tools: list[BaseTool] = [check_order_status, process_refund, escalate_to_human]
    tool_node = ToolNode(all_tools)

    # --- Build the graph ---
    graph = StateGraph(SupportState)

    # Add nodes
    graph.add_node("router_node", router_node)
    graph.add_node(
        "order_node",
        _specialist_node(order_agent, SYSTEM_PROMPTS["order"]),
    )
    graph.add_node(
        "refund_node",
        _specialist_node(refund_agent, SYSTEM_PROMPTS["refund"]),
    )
    graph.add_node(
        "escalation_node",
        _specialist_node(escalation_agent, SYSTEM_PROMPTS["escalation"]),
    )
    graph.add_node("tools", tool_node)

    # Entry point
    graph.add_edge(START, "router_node")

    # Router → specialist (conditional based on classification)
    graph.add_conditional_edges("router_node", routing_decision)

    # Each specialist → either run tools or finish
    for specialist in ("order_node", "refund_node", "escalation_node"):
        graph.add_conditional_edges(specialist, should_continue)

    # After tools execute, go back to the same specialist for a final response.
    # We figure out which specialist to return to based on state["route"].
    def after_tools(state: SupportState) -> str:
        return routing_decision(state)  # re-use the same mapping

    graph.add_conditional_edges("tools", after_tools)

    return graph.compile()
