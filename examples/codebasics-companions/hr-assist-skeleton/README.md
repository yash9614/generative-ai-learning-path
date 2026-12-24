# HR Assist Skeleton (LangGraph + MCP)

Simplified outline inspired by the Codebasics HR Assist project (`GenAI_Project3_Resources` in bode_casics_aigen).

## Goal
An agent that helps with employee onboarding by calling tools (create employee record, send welcome email, assign equipment) exposed via MCP, with optional human approval for sensitive steps.

## Files in this folder

- [`mcp_hr_server.py`](mcp_hr_server.py) — FastMCP server with onboarding tools + policy resource
- [`agent_outline.py`](agent_outline.py) — LangGraph agent that binds similar tools (local demo version)

## Suggested Architecture

```mermaid
flowchart TD
    User[HR User] --> API[FastAPI /onboard]
    API --> Agent[LangGraph Agent]
    Agent --> MCP[MCP Server: HR Tools]
    MCP --> Tools[create_employee, assign_laptop, send_welcome]
    Agent -->|high risk| HITL[Interrupt for approval]
    HITL --> Agent
```

## Tools to implement (on MCP server)

- `create_employee(name, email, role, start_date)` — returns employee ID
- `assign_equipment(employee_id, laptop_type)` — returns ticket ID
- `send_welcome_email(employee_id)` — returns status (or requires approval)
- Resource: `company_onboarding_policy`

## Next steps

1. Run `mcp_hr_server.py` (or connect via MCP client).
2. Extend `agent_outline.py` to use real MCP tools (see industrial practices in the agentic path).
3. Add an interrupt on `send_welcome_email` or high-value actions (pattern from `../langgraph/08_hitl_approval.py`).
4. Wrap with FastAPI + Docker for a demoable project.
5. Add a small evaluation set (correct tool selection + approval flow).

This skeleton is intentionally lightweight. Complete it using the industrial MCP practices and HITL patterns from the companion [agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path).
