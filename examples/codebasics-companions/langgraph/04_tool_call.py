"""Adapted from Codebasics langgraph-crash-course 4_tool_call.ipynb
Basic tool calling with a weather tool.
"""
import os
from typing import Annotated
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()


class State(TypedDict):
    messages: Annotated[list, add_messages]


@tool
def get_weather(location: str) -> str:
    """Get the current weather for a location."""
    return f"The weather in {location} is sunny and 25°C."


tools = [get_weather]
model_name = os.getenv("LANGGRAPH_MODEL", "groq:llama-3.3-70b-versatile")
llm = init_chat_model(model_name, temperature=0)
llm_with_tools = llm.bind_tools(tools)


def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile()

if __name__ == "__main__":
    result = graph.invoke({"messages": [{"role": "user", "content": "What's the weather in Mumbai?"}]})
    print(result["messages"][-1].content)
