"""Adapted from Codebasics langgraph-crash-course 8_HITL.py
Human-in-the-loop approval for a sensitive tool (stock purchase).
Uses interrupt() + Command(resume=...) + InMemorySaver.
"""
import os
from typing import Annotated
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

load_dotenv()


class State(TypedDict):
    messages: Annotated[list, add_messages]


@tool
def get_stock_price(symbol: str) -> float:
    """Return the current price of a stock given the stock symbol."""
    return {"MSFT": 200.3, "AAPL": 100.4, "AMZN": 150.0, "RIL": 87.6}.get(symbol, 0.0)


@tool
def buy_stocks(symbol: str, quantity: int, total_price: float) -> str:
    """Buy stocks given the stock symbol and quantity. Requires approval."""
    decision = interrupt(f"Approve buying {quantity} {symbol} stocks for ${total_price:.2f}?")
    if decision == "yes":
        return f"You bought {quantity} shares of {symbol} for a total price of {total_price}"
    return "Buying declined."


tools = [get_stock_price, buy_stocks]

# Prefer Groq if available; fall back to OpenAI or the model set in env
model_name = os.getenv("LANGGRAPH_MODEL", "groq:openai/gpt-oss-120b")
llm = init_chat_model(model_name, temperature=0)
llm_with_tools = llm.bind_tools(tools)


def chatbot_node(state: State):
    msg = llm_with_tools.invoke(state["messages"])
    return {"messages": [msg]}


memory = InMemorySaver()
builder = StateGraph(State)
builder.add_node("chatbot", chatbot_node)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "buy_thread"}}


if __name__ == "__main__":
    # Step 1: price query
    state = graph.invoke(
        {"messages": [{"role": "user", "content": "What is the current price of 10 MSFT stocks?"}]},
        config=config,
    )
    print(state["messages"][-1].content)

    # Step 2: buy request (will interrupt)
    state = graph.invoke(
        {"messages": [{"role": "user", "content": "Buy 10 MSFT stocks at current price."}]},
        config=config,
    )
    print("Interrupt:", state.get("__interrupt__"))

    decision = input("Approve (yes/no): ")
    state = graph.invoke(Command(resume=decision), config=config)
    print(state["messages"][-1].content)
