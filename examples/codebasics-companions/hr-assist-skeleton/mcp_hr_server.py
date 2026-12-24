"""HR Assist MCP Server skeleton
Inspired by Codebasics GenAI_Project3_Resources HR Assist.
Exposes tools for employee onboarding.
"""
from mcp.server.fastmcp import FastMCP
import uuid

mcp = FastMCP("HR_Assist_Server")

# In-memory store for demo
employees = {}

@mcp.tool()
def create_employee(name: str, email: str, role: str, start_date: str) -> str:
    """Create a new employee record and return the employee ID."""
    emp_id = str(uuid.uuid4())[:8]
    employees[emp_id] = {"name": name, "email": email, "role": role, "start_date": start_date}
    return f"Employee created with ID: {emp_id}"

@mcp.tool()
def assign_equipment(employee_id: str, laptop_type: str) -> str:
    """Assign equipment (laptop) to an employee and return a ticket ID."""
    if employee_id not in employees:
        return "Error: Employee not found."
    ticket = f"EQ-{uuid.uuid4().hex[:6].upper()}"
    return f"Assigned {laptop_type} to {employee_id}. Ticket: {ticket}"

@mcp.tool()
def send_welcome_email(employee_id: str) -> str:
    """Send a welcome email to the new employee. (In production, this would trigger real email.)"""
    if employee_id not in employees:
        return "Error: Employee not found."
    name = employees[employee_id]["name"]
    return f"Welcome email queued for {name} ({employee_id})."

@mcp.resource("resource://hr/onboarding_policy")
def onboarding_policy() -> str:
    """Return the company onboarding policy."""
    return """Onboarding Policy:
1. Create employee record first.
2. Assign equipment within 1 business day.
3. Send welcome email after equipment is assigned.
4. High-value actions may require manager approval."""

if __name__ == "__main__":
    mcp.run()
