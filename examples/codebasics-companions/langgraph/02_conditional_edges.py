"""Adapted from Codebasics langgraph-crash-course 2_graph_with_condition.ipynb
Conditional routing based on target currency.
"""
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END


class PortfolioState(TypedDict):
    amount_usd: float
    total_usd: float
    target_currency: Literal["INR", "EUR"]
    total: float


def calc_total(state: PortfolioState) -> dict:
    return {"total_usd": state["amount_usd"] * 1.08}


def convert_to_inr(state: PortfolioState) -> dict:
    return {"total": state["total_usd"] * 85}


def convert_to_eur(state: PortfolioState) -> dict:
    return {"total": state["total_usd"] * 0.9}


def choose_conversion(state: PortfolioState) -> str:
    return state["target_currency"]


builder = StateGraph(PortfolioState)
builder.add_node("calc_total", calc_total)
builder.add_node("convert_to_inr", convert_to_inr)
builder.add_node("convert_to_eur", convert_to_eur)

builder.add_edge(START, "calc_total")
builder.add_conditional_edges(
    "calc_total",
    choose_conversion,
    {
        "INR": "convert_to_inr",
        "EUR": "convert_to_eur",
    },
)
builder.add_edge("convert_to_inr", END)
builder.add_edge("convert_to_eur", END)

graph = builder.compile()

if __name__ == "__main__":
    print(graph.invoke({"amount_usd": 100000, "target_currency": "INR"}))
    print(graph.invoke({"amount_usd": 100000, "target_currency": "EUR"}))
