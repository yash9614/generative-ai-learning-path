# Codebasics Practical Companions — Adapted Examples

Clean, adapted starters based on the Codebasics materials in [bode_casics_aigen](https://github.com/yash9614/bode_casics_aigen).

These are simplified for learning: environment variables for keys, minimal dependencies, and clear comments. Prefer Groq or any OpenAI-compatible endpoint where possible.

## Contents

- [`langgraph/`](langgraph/) — Adapted progressive examples (simple graph, conditional, tool agent, HITL)
- [`mcp/`](mcp/) — Simple FastMCP server + client (policy resource + weather tool)
- [`hr-assist-skeleton/`](hr-assist-skeleton/) — Outline of an HR onboarding agent using LangGraph + MCP tools

See the full mapping in [04-Agents-and-LangGraph/CODEBASICS-PRACTICAL-COMPANIONS.md](../../04-Agents-and-LangGraph/CODEBASICS-PRACTICAL-COMPANIONS.md).

## Setup

```bash
uv add langgraph langchain langchain-openai python-dotenv mcp
cp .env.example .env   # if present, or create one
# Add GROQ_API_KEY or OPENAI_API_KEY
```

Never hardcode API keys.
