"""
run.py — Entry point for the customer support agent.

Usage (single query):
    python run.py "What is the status of order ORD-1001?"

Usage (interactive loop):
    python run.py

The agent maintains conversation history within an interactive session
so you can ask follow-up questions naturally.
"""

import sys
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

# Load ANTHROPIC_API_KEY from .env before importing graph
load_dotenv()

from graph import build_graph  # noqa: E402 — must come after load_dotenv


def run_single_query(query: str) -> None:
    """Run one query and print the final response."""
    graph = build_graph()

    print(f"\nCustomer: {query}")
    print("Agent:   ", end="", flush=True)

    # Invoke the graph with a single human message
    result = graph.invoke({"messages": [HumanMessage(content=query)]})

    # The last AIMessage in the state is the agent's final response
    last_ai = next(
        (m for m in reversed(result["messages"]) if isinstance(m, AIMessage)),
        None,
    )
    print(last_ai.content if last_ai else "[No response generated]")


def run_interactive() -> None:
    """
    Start an interactive REPL that maintains conversation history.
    Type 'quit' or 'exit' to stop.
    """
    graph = build_graph()
    # Conversation history persists across turns within this session
    history: list = []

    print("Customer Support Agent — type 'quit' to exit\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        # Append new message to running history
        history.append(HumanMessage(content=user_input))

        result = graph.invoke({"messages": history})

        # Pull out all new messages added this turn and update history
        history = result["messages"]

        # Print only the final AI response
        last_ai = next(
            (m for m in reversed(history) if isinstance(m, AIMessage)),
            None,
        )
        response_text = last_ai.content if last_ai else "[No response]"
        print(f"Agent: {response_text}\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Single query mode: python run.py "your question here"
        query = " ".join(sys.argv[1:])
        run_single_query(query)
    else:
        # Interactive mode: python run.py
        run_interactive()
