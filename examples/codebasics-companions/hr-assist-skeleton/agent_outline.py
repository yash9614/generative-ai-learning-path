"""HR Assist LangGraph agent outline
Binds tools from an MCP server (or local tools for demo) and optionally adds HITL.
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
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# Demo tools (replace with MCP client tools in a full implementation)
@tool
def create_employee(name: str, email: str, role: str, start_date: str) -> str:
    """Create a new employee record."""
    return f"Created employee {name} ({email}) as {role} starting {start_date}. ID: EMP-001"

@tool
def assign_equipment(employee_id: str, laptop_type: str) -> str:
    """Assign equipment to employee."""
    return f"Assigned {laptop_type} to {employee_id}. Ticket: EQ-123456"

@tool
def send_welcome_email(employee_id: str) -> str:
    """Send welcome email (requires approval in production)."""
    return f"Welcome email sent to {employee_id}."

tools = [create_employee, assign_equipment, send_welcome_email]

model_name = os.getenv("LANGGRAPH_MODEL", "groq:llama-3.3-70b-versatile")
llm = init_chat_model(model_name, temperature=0)
llm_with_tools = llm.bind_tools(tools)

class State(TypedDict):
    messages: Annotated[list, add_messages]

def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

memory = MemorySaver()
builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile(checkpointer=memory)

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "hr_demo"}}
    result = graph.invoke({
        "messages": [{"role": "user", "content": "Onboard a new software engineer named Priya Sharma, email priya@example.com, start date 2026-01-15. Assign a MacBook and send welcome email."}]
    }, config)
    print(result["messages"][-1].content)
