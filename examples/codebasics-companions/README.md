# Codebasics Practical Companions — Adapted Examples

Clean, adapted starters based on the Codebasics materials in [bode_casics_aigen](https://github.com/yash9614/bode_casics_aigen).

These are simplified for learning: environment variables for keys, minimal dependencies, and clear comments. Prefer Groq or any OpenAI-compatible endpoint where possible.

## Contents

- [`langgraph/`](langgraph/) — Progressive adapted examples:
  - `01_simple_graph.py` — State, nodes, edges
  - `02_conditional_edges.py` — Conditional routing
  - `04_tool_call.py` — Basic tool calling
  - `05_tool_agent.py` — Full tool-calling agent
  - `06_memory.py` — InMemorySaver + thread_id
  - `08_hitl_approval.py` — Interrupt + resume for approvals
- [`mcp/`](mcp/) — Simple FastMCP server (policy resource + weather tool)
- [`hr-assist-skeleton/`](hr-assist-skeleton/) — HR onboarding agent (MCP server + LangGraph agent outline)
- [`travel-assistant-skeleton/`](travel-assistant-skeleton/) — Travel planning agent outline

See the full mapping in [04-Agents-and-LangGraph/CODEBASICS-PRACTICAL-COMPANIONS.md](../../04-Agents-and-LangGraph/CODEBASICS-PRACTICAL-COMPANIONS.md).

## Setup

```bash
uv add langgraph langchain langchain-openai python-dotenv mcp
# or: pip install langgraph langchain langchain-openai python-dotenv mcp
cp .env.example .env   # if present, or create one
# Add GROQ_API_KEY or OPENAI_API_KEY
```

Never hardcode API keys.

## Recommended hands-on order

1. Run the LangGraph examples in numerical order (01 → 02 → 04 → 05 → 06 → 08).
2. Try the MCP server.
3. Extend the HR Assist or Travel Assistant skeletons into a small demoable project.
