"""Adapted from Codebasics langgraph-crash-course 6_memory.ipynb
Conversation memory across turns using InMemorySaver and thread_id (lost when the process exits).
"""
import os
from typing import Annotated
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()


class State(TypedDict):
    messages: Annotated[list, add_messages]


model_name = os.getenv("LANGGRAPH_MODEL", "groq:openai/gpt-oss-120b")
llm = init_chat_model(model_name, temperature=0)


def chatbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}


memory = InMemorySaver()
builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "memory_demo"}}

if __name__ == "__main__":
    # First turn
    r1 = graph.invoke({"messages": [{"role": "user", "content": "My name is Alex."}]}, config)
    print(r1["messages"][-1].content)

    # Second turn — should remember the name
    r2 = graph.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, config)
    print(r2["messages"][-1].content)
