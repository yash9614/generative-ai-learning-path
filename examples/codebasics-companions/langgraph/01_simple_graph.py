"""Adapted from Codebasics langgraph-crash-course 1_simple_graph.ipynb
Simple state graph: nodes, edges, partial updates.
"""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class PortfolioState(TypedDict):
    amount_usd: float
    total_usd: float
    total_inr: float


def calc_total(state: PortfolioState) -> dict:
    return {"total_usd": state["amount_usd"] * 1.08}


def convert_to_inr(state: PortfolioState) -> dict:
    return {"total_inr": state["total_usd"] * 85}


builder = StateGraph(PortfolioState)
builder.add_node("calc_total", calc_total)
builder.add_node("convert_to_inr", convert_to_inr)
builder.add_edge(START, "calc_total")
builder.add_edge("calc_total", "convert_to_inr")
builder.add_edge("convert_to_inr", END)
graph = builder.compile()

if __name__ == "__main__":
    result = graph.invoke({"amount_usd": 100000})
    print(result)
