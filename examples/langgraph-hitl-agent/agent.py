"""Small LangGraph 1.x agent with tools and human-in-the-loop approval.

The agent can look up an order and request a refund. The refund tool pauses the
graph with interrupt(). The checkpointer saves the paused state, and
Command(resume=...) continues it with the human decision.

Modes (LLM_PROVIDER):
  offline (default)  scripted fake model. No API key.
  groq               Groq chat model (GROQ_API_KEY, GROQ_MODEL).
  openai             OpenAI chat model (OPENAI_API_KEY, OPENAI_MODEL).

Usage (from the repo root):
  uv run python examples/langgraph-hitl-agent/agent.py
  uv run python examples/langgraph-hitl-agent/agent.py --decision no
  LLM_PROVIDER=groq uv run --extra core python examples/langgraph-hitl-agent/agent.py --interactive
"""
from __future__ import annotations

import argparse
import os
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

load_dotenv()

ORDERS = {
    "A-100": {"item": "wireless mouse", "amount": 24.00, "status": "delivered"},
    "A-200": {"item": "gift card", "amount": 50.00, "status": "delivered"},
}
REFUNDS: list[str] = []


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by id and return the item, amount and status."""
    order = ORDERS.get(order_id)
    if order is None:
        return f"No order {order_id}."
    return f"Order {order_id}: {order['item']}, {order['amount']:.2f} USD, {order['status']}."


@tool
def request_refund(order_id: str) -> str:
    """Request a refund for an order. A human must approve before the refund is recorded."""
    order = ORDERS.get(order_id)
    if order is None:
        return f"No order {order_id}."
    decision = interrupt({
        "action": "refund",
        "order_id": order_id,
        "amount": order["amount"],
        "question": f"Approve a refund of {order['amount']:.2f} USD for order {order_id}?",
    })
    if str(decision).strip().lower() in {"yes", "y", "approve", "approved"}:
        REFUNDS.append(order_id)
        return f"Refund approved for order {order_id}."
    return f"Refund declined for order {order_id}."


TOOLS = [lookup_order, request_refund]


class OfflineToolModel(BaseChatModel):
    """Scripted model: look up the order, then request a refund, then report the tool result."""

    @property
    def _llm_type(self) -> str:
        return "offline-tool-model"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        if not tool_msgs:
            reply = AIMessage(content="", tool_calls=[{
                "name": "lookup_order", "args": {"order_id": "A-100"},
                "id": "call-lookup", "type": "tool_call",
            }])
        elif tool_msgs[-1].name == "lookup_order":
            reply = AIMessage(content="", tool_calls=[{
                "name": "request_refund", "args": {"order_id": "A-100"},
                "id": "call-refund", "type": "tool_call",
            }])
        else:
            reply = AIMessage(content=str(tool_msgs[-1].content))
        return ChatResult(generations=[ChatGeneration(message=reply)])


def make_llm(provider: str):
    if provider == "offline":
        return OfflineToolModel()
    from langchain.chat_models import init_chat_model
    if provider == "groq":
        return init_chat_model(os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), model_provider="groq", temperature=0)
    if provider == "openai":
        return init_chat_model(os.getenv("OPENAI_MODEL", "gpt-6-luna"), model_provider="openai", reasoning_effort="none")
    raise SystemExit("LLM_PROVIDER must be offline, groq or openai")


def build_graph(provider: str):
    llm = make_llm(provider).bind_tools(TOOLS)

    def chatbot(state: MessagesState):
        return {"messages": [llm.invoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("chatbot", chatbot)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge(START, "chatbot")
    builder.add_conditional_edges("chatbot", tools_condition)
    builder.add_edge("tools", "chatbot")
    return builder.compile(checkpointer=InMemorySaver())


def interrupt_payload(state: dict[str, Any]):
    items = state.get("__interrupt__") or []
    if not items:
        return None
    return items[0].value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=["offline", "groq", "openai"], default=os.getenv("LLM_PROVIDER", "offline"))
    parser.add_argument("--decision", default="yes", help="Approval used when not interactive: yes or no")
    parser.add_argument("--interactive", action="store_true", help="Ask for the approval on the terminal")
    parser.add_argument("--question", default="Please refund order A-100.")
    args = parser.parse_args()

    graph = build_graph(args.provider)
    config = {"configurable": {"thread_id": "refund-demo"}, "recursion_limit": 12}
    print(f"Provider: {args.provider}")
    print(f"User: {args.question}")

    state = graph.invoke({"messages": [HumanMessage(content=args.question)]}, config)
    pending = interrupt_payload(state)
    if pending is None:
        print("No approval was requested.")
        print(f"Assistant: {state['messages'][-1].content}")
        return

    print(f"Paused for approval: {pending['question']}")
    saved = graph.get_state(config)
    print(f"Checkpoint saved: next node = {saved.next}")

    decision = input("Approve (yes/no): ").strip() if args.interactive else args.decision
    print(f"Human decision: {decision}")
    state = graph.invoke(Command(resume=decision), config)
    print(f"Assistant: {state['messages'][-1].content}")
    print(f"Recorded refunds: {REFUNDS or 'none'}")


if __name__ == "__main__":
    main()
