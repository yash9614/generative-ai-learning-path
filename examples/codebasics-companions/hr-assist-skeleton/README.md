# HR Assist Skeleton (LangGraph + MCP)

Simplified outline inspired by the Codebasics HR Assist project (`GenAI_Project3_Resources` in bode_casics_aigen).

## Goal
An agent that helps with employee onboarding by calling tools (create employee record, send welcome email, assign equipment) exposed via MCP, with optional human approval for sensitive steps.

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

1. Implement the MCP server with the tools above (start from the simple MCP example in `../mcp/`).
2. Build a LangGraph agent that binds the MCP tools.
3. Add an interrupt on `send_welcome_email` or high-value actions.
4. Wrap with FastAPI + Docker for a demoable project.
5. Add a small evaluation set (correct tool selection + approval flow).

This skeleton is intentionally lightweight. Complete it using the industrial MCP practices and HITL patterns from the companion agentic-ai-learning-path.
