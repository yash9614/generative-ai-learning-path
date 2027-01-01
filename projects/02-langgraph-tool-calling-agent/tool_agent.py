"""Must-do project 2: a self-contained LangGraph tool-calling agent.

Tools: look up an order, convert currency, estimate the delivery date.
Offline by default; set LLM_PROVIDER=groq or openai for a real model.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import date, timedelta
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

load_dotenv()

ORDERS = {
    "A-100": {"item": "wireless mouse", "amount": 24.0, "ordered": "2026-01-10", "days": 5},
    "A-200": {"item": "keyboard", "amount": 60.0, "ordered": "2026-01-12", "days": 3},
}
RATES = {"USD": 1.0, "INR": 85.0, "EUR": 0.92}  # fixed sample rates


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by its id, for example A-100."""
    order = ORDERS.get(order_id)
    if order is None:
        raise ValueError(f"Unknown order {order_id}")
    return json.dumps({"order_id": order_id, "item": order["item"], "amount_usd": order["amount"]})


@tool
def convert_currency(amount_usd: float, currency: str) -> str:
    """Convert a USD amount to USD, INR or EUR using fixed sample rates."""
    currency = currency.upper()
    if currency not in RATES:
        raise ValueError(f"Unsupported currency {currency}")
    return f"{amount_usd * RATES[currency]:.2f} {currency}"


@tool
def estimate_delivery(order_id: str) -> str:
    """Return the estimated delivery date for an order."""
    if order_id not in ORDERS:
        raise ValueError(f"Unknown order {order_id}")
    order = ORDERS[order_id]
    return (date.fromisoformat(order["ordered"]) + timedelta(days=order["days"])).isoformat()


TOOLS = [lookup_order, convert_currency, estimate_delivery]


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def offline_model(messages: list[AnyMessage], loop: bool = False) -> AIMessage:
    """Scripted model. The loop mode keeps calling a tool to demonstrate the limit."""
    question = next(str(m.content) for m in messages if isinstance(m, HumanMessage))
    results = [m for m in messages if isinstance(m, ToolMessage)]
    match = re.search(r"A-\d+", question)
    order_id = match.group(0) if match else "A-100"

    def call(name: str, args: dict) -> AIMessage:
        return AIMessage(content="", tool_calls=[{
            "name": name, "args": args, "id": f"call-{len(results) + 1}", "type": "tool_call",
        }])

    if loop:
        return call("lookup_order", {"order_id": order_id})
    if not results:
        if "deliver" in question.lower():
            return call("estimate_delivery", {"order_id": order_id})
        return call("lookup_order", {"order_id": order_id})
    last = results[-1]
    if last.status == "error":
        return AIMessage(content=f"Could not answer: {last.content}")
    if last.name == "lookup_order":
        data = json.loads(str(last.content))
        currency = next((c for c in ("INR", "EUR") if c.lower() in question.lower()), None)
        if currency:
            return call("convert_currency", {"amount_usd": data["amount_usd"], "currency": currency})
        return AIMessage(content=f"Order {order_id} is a {data['item']} costing {data['amount_usd']:.2f} USD.")
    if last.name == "estimate_delivery":
        return AIMessage(content=f"Order {order_id} should arrive on {last.content}.")
    return AIMessage(content=f"Order {order_id} costs {last.content}.")


def make_llm(provider: str, loop: bool = False):
    if provider == "offline":
        return lambda messages: offline_model(messages, loop=loop)
    if provider not in {"groq", "openai"}:
        raise ValueError("LLM_PROVIDER must be offline, groq or openai")
    from langchain.chat_models import init_chat_model
    if provider == "groq":
        llm = init_chat_model(os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), model_provider="groq", temperature=0)
    else:
        llm = init_chat_model(os.getenv("OPENAI_MODEL", "gpt-6-luna"), model_provider="openai", reasoning_effort="none")
    bound = llm.bind_tools(TOOLS)
    return lambda messages: bound.invoke(messages)


def run(question: str, provider: str = "offline", max_model_steps: int = 5,
        recursion_limit: int = 20, loop: bool = False, llm=None) -> dict:
    """Create a fresh graph for this run; no conversation state is shared."""
    if max_model_steps < 1:
        raise ValueError("max_model_steps must be at least 1")
    model = llm or make_llm(provider, loop=loop)
    tools = {t.name: t for t in TOOLS}
    # Counters belong to this run only and survive a recursion-limit exception.
    trace: dict = {"model_steps": 0, "tool_calls": [], "answer": "", "status": "running"}
    system = SystemMessage(content="You are an order assistant. Use the tools and answer briefly.")

    def agent(state: State):
        if trace["model_steps"] >= max_model_steps:
            trace["status"] = "step_limit"
            trace["answer"] = f"Stopped after {max_model_steps} model steps without a final answer. Try a simpler question."
            return {"messages": [AIMessage(content=trace["answer"])]}
        reply = model([system, *state["messages"]])
        trace["model_steps"] += 1
        if not reply.tool_calls:
            trace["status"] = "completed"
            trace["answer"] = str(reply.text) if reply.text else str(reply.content)
        return {"messages": [reply]}

    def execute(state: State):
        messages = []
        for call in state["messages"][-1].tool_calls:
            try:
                selected = tools.get(call["name"])
                if selected is None:
                    raise ValueError(f"Unknown tool {call['name']}")
                content, status = str(selected.invoke(call["args"])), "success"
            except Exception as exc:  # return tool errors to the model as observations
                content, status = f"Error: {exc}", "error"
            trace["tool_calls"].append({"tool": call["name"], "status": status, "result": content})
            messages.append(ToolMessage(content=content, tool_call_id=call["id"], name=call["name"], status=status))
        return {"messages": messages}

    def route(state: State):
        return "tools" if trace["status"] == "running" else END

    builder = StateGraph(State)
    builder.add_node("agent", agent)
    builder.add_node("tools", execute)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")
    graph = builder.compile()
    started = time.perf_counter()
    try:
        graph.invoke({"messages": [HumanMessage(content=question)]}, {"recursion_limit": recursion_limit})
    except GraphRecursionError:
        trace["status"] = "recursion_limit"
        trace["answer"] = f"Stopped at the recursion limit of {recursion_limit}. Try a simpler question."
    trace["latency_ms"] = (time.perf_counter() - started) * 1000
    return trace


def show(label: str, question: str, result: dict) -> None:
    print(f"--- {label} ---")
    print(f"User: {question}")
    calls = result["tool_calls"]
    if len(calls) > 5:
        print(f"Tools: {len(calls)} calls, last tool {calls[-1]['tool']}")
    else:
        for c in calls:
            print(f"Tool {c['tool']} ({c['status']}): {c['result']}")
    print(f"Assistant: {result['answer']}")
    print(f"Status: {result['status']}; model steps: {result['model_steps']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["offline", "groq", "openai"], default=os.getenv("LLM_PROVIDER", "offline"))
    parser.add_argument("--question")
    parser.add_argument("--max-steps", type=int, default=5)
    args = parser.parse_args()
    print(f"Provider: {args.provider}")
    if args.question:
        show("question", args.question, run(args.question, args.provider, args.max_steps))
        return
    for question in ("How much is order A-100 in INR?", "When will A-200 be delivered?", "Look up order A-999."):
        show("question", question, run(question, args.provider, args.max_steps))
    if args.provider == "offline":
        q = "How much is order A-100?"
        show("step limit", q, run(q, "offline", max_model_steps=2, loop=True))
        show("recursion limit", q, run(q, "offline", max_model_steps=50, recursion_limit=4, loop=True))


if __name__ == "__main__":
    main()
