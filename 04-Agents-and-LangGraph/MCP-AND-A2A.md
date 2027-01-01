# MCP and A2A: Tools, Resources, Prompts, and Agent-to-Agent Communication

> Short, runnable guide to the **Model Context Protocol (MCP)** and **Agent-to-Agent (A2A)**. Overview-level context is in [Context Engineering & Modern Post-Training §2](../02-LangChain-Basics/CONTEXT-ENGINEERING-AND-MODERN-POST-TRAINING.md#2-protocols-mcp-and-a2a-overview); interview answers are in [INTERVIEW-ADDITIONS-TARGET-ROLES.md §B](../INTERVIEW-ADDITIONS-TARGET-ROLES.md#b-mcp-and-a2a-must). **Canonical source for MCP and A2A depth:** [agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path). This guide is the introduction.

Verified with the official Python MCP SDK `mcp==1.30.0` (`mcp.server.fastmcp.FastMCP`).

**Pin `mcp` to 1.x.** The current `mcp` 2.x (latest on PyPI: 2.4.1) renamed `FastMCP` to `MCPServer` (`from mcp.server.mcpserver import MCPServer`), so the demo in this guide fails on 2.x with `ModuleNotFoundError: No module named 'mcp.server.fastmcp'`. The root [`pyproject.toml`](../pyproject.toml) pins `mcp==1.30.0` in the `mcp` extra: install with `uv sync --extra mcp`, or `pip install "mcp==1.30.0"`.

---

## 1. Why MCP?

Without a standard, every app integrates every tool with custom code: $M$ apps × $N$ tools integrations. MCP defines one protocol so a tool/data provider writes **one server**, and any MCP-compatible host can use it.

| Primitive | Controlled by | Purpose | Example |
|-----------|---------------|---------|---------|
| **Tools** | Model (the LLM decides to call) | Actions with side effects or computation | search notes, create ticket |
| **Resources** | Application (host decides to include) | Read-only data identified by URI | `notes://index` |
| **Resource templates** | Application | Parameterized resource URIs | `notes://{note_id}` |
| **Prompts** | User (chosen explicitly) | Reusable prompt templates | "quiz me on MCP" |

| Transport | Use |
|-----------|-----|
| **stdio** | Local server launched as a subprocess by the client |
| **Streamable HTTP** | Remote servers over HTTP |

```mermaid
flowchart LR
    H[Host app / agent] <-->|MCP client| C[MCP client]
    C <-->|stdio or Streamable HTTP| S1[MCP server: notes]
    C <-->|stdio or Streamable HTTP| S2[MCP server: database]
    S1 --- T[Tools / Resources / Prompts]
```

## 2. MCP Server (FastMCP)

```python
"""A small MCP server exposing tools, a resource, a resource template and a prompt.

Run over stdio (the client launches this file as a subprocess):
    python mcp_learning_server.py
"""
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("learning-notes")

NOTES = {
    "langgraph": "LangGraph models agents as graphs with state, nodes and edges.",
    "mcp": "MCP standardizes how AI apps connect to tools, resources and prompts.",
    "pgvector": "pgvector adds vector similarity search to PostgreSQL.",
}


@mcp.tool()
def search_notes(query: str) -> list[str]:
    """Search the learning notes and return matching note ids."""
    q = query.lower()
    return [k for k, v in NOTES.items() if q in k or q in v.lower()]


@mcp.tool()
def add_note(note_id: str, text: str) -> str:
    """Add or replace a note."""
    NOTES[note_id] = text
    return f"saved {note_id}"


@mcp.resource("notes://index")
def notes_index() -> str:
    """List all note ids (application-controlled read-only data)."""
    return "\n".join(sorted(NOTES))


@mcp.resource("notes://{note_id}")
def read_note(note_id: str) -> str:
    """Resource template: read one note by id."""
    return NOTES.get(note_id, f"no note named {note_id}")


@mcp.prompt()
def quiz_me(topic: str) -> str:
    """User-controlled prompt template for quizzing on a topic."""
    return f"Ask me three interview questions about {topic}, one at a time."


if __name__ == "__main__":
    mcp.run()  # stdio transport by default
```

## 3. MCP Client

```python
"""MCP client: launches the server over stdio, lists capabilities and calls them."""
import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).with_name("mcp_learning_server.py")


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("tools:", [t.name for t in tools.tools])

            result = await session.call_tool("search_notes", {"query": "vector"})
            print("search_notes:", [c.text for c in result.content])

            resources = await session.list_resources()
            print("resources:", [str(r.uri) for r in resources.resources])

            templates = await session.list_resource_templates()
            print("templates:", [t.uriTemplate for t in templates.resourceTemplates])

            note = await session.read_resource("notes://langgraph")
            print("notes://langgraph:", note.contents[0].text)

            prompts = await session.list_prompts()
            print("prompts:", [p.name for p in prompts.prompts])
            quiz = await session.get_prompt("quiz_me", {"topic": "MCP"})
            print("quiz_me:", quiz.messages[0].content.text)


if __name__ == "__main__":
    asyncio.run(main())
```

Run: `python mcp_learning_client.py`. The client starts the server as a subprocess over stdio. Expected output (abridged):

```text
tools: ['search_notes', 'add_note']
search_notes: ['pgvector']
resources: ['notes://index']
templates: ['notes://{note_id}']
notes://langgraph: LangGraph models agents as graphs with state, nodes and edges.
prompts: ['quiz_me']
quiz_me: Ask me three interview questions about MCP, one at a time.
```

## 4. Using MCP Tools in a LangChain / LangGraph Agent

`langchain-mcp-adapters` converts MCP tools into LangChain tools:

```python
import sys
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient

client = MultiServerMCPClient({
    "notes": {"transport": "stdio", "command": sys.executable, "args": ["starter-templates/mcp_learning_server.py"]},
})
tools = await client.get_tools()          # async
agent = create_agent(ChatGroq(model="openai/gpt-oss-20b"), tools)
result = await agent.ainvoke({"messages": [{"role": "user", "content": "Find notes about vectors"}]})
```

## 5. MCP Security Checklist

- Treat tool **descriptions** and **results** as untrusted input (tool poisoning / indirect prompt injection).
- Pin and review third-party servers; run them with least privilege.
- Authenticate remote servers (MCP authorization uses OAuth for HTTP transports); never expose an unauthenticated server with write tools.
- Require human approval for destructive actions.
- Validate tool arguments server-side.

## 6. A2A: Agent-to-Agent

**A2A** lets independent agents — possibly built with different frameworks — discover each other and exchange tasks.

| Concept | Meaning |
|---------|---------|
| **Agent Card** | JSON document (usually at `/.well-known/agent-card.json`) describing the agent's name, URL, skills, and supported authentication |
| **Task** | A unit of work sent to a remote agent, with a lifecycle (submitted → working → completed / failed / rejected ...) |
| **Message / Artifact** | Inputs exchanged between agents, and outputs produced by a task |
| **Streaming / push notifications** | Receive task updates as they happen or via webhook |

```mermaid
sequenceDiagram
    participant O as Orchestrator agent (A2A client)
    participant R as Remote agent (A2A server)
    O->>R: GET /.well-known/agent-card.json
    R-->>O: Agent Card (skills, auth)
    O->>R: message/send (task)
    R-->>O: task status / artifacts
    R->>R: may call its own MCP tools
```

**MCP vs A2A:** MCP connects an agent to **tools and data**; A2A connects an agent to **other agents**. A remote A2A agent may itself use MCP servers for its tools.

Minimal client flow (protocol level, JSON-RPC over HTTP):

1. `GET /.well-known/agent-card.json` to discover skills and auth requirements.
2. Authenticate as required by the card (e.g. API key or OAuth token).
3. Send a message (e.g. JSON-RPC method `message/send`) to create a task.
4. Poll `tasks/get` or subscribe to updates until the task completes; read the artifacts.

Security: authenticate callers, authorize per skill/scope, don't trust a client's self-declared identity, and treat remote agent outputs as untrusted.

## Practice
1. Run the client and add a new tool to the server; confirm it appears in `list_tools`.
2. Add a resource template for notes by topic.
3. Connect the server to a LangGraph agent with `langchain-mcp-adapters` using Groq.
4. Explain when you would expose a capability as an MCP tool vs an A2A agent.

**Back to:** [04-Agents-and-LangGraph](README.md) · [Main README](../README.md)



> **Go deeper:** [`agentic-ai-learning-path`](https://github.com/yash9614/agentic-ai-learning-path) is the single home for MCP and A2A depth. The links below point to files on its `main` branch, which exist once the sessions 33–34 pull request there is merged.
> - Course MCP project (tools, prompts, resources, templates, subscriptions; HTTP and stdio): [examples/course-mcp-project](https://github.com/yash9614/agentic-ai-learning-path/blob/main/examples/course-mcp-project/README.md)
> - Course A2A project and A2A auth project (401 vs `REJECTED`, action-level scopes): [examples/course-a2a-project](https://github.com/yash9614/agentic-ai-learning-path/blob/main/examples/course-a2a-project/README.md) · [examples/course-a2a-auth-project](https://github.com/yash9614/agentic-ai-learning-path/blob/main/examples/course-a2a-auth-project/README.md)
> - LangSmith RAG tracing and evaluation demo (synthetic dataset, `client.evaluate`, P50/P99): [examples/langsmith-rag-eval](https://github.com/yash9614/agentic-ai-learning-path/blob/main/examples/langsmith-rag-eval/README.md)
> - Guides: [MCP prompts, resources, subscriptions and gaps](https://github.com/yash9614/agentic-ai-learning-path/blob/main/07-mcp-integration/MCP-RESOURCES-SUBSCRIPTIONS-AND-A2A-SECURITY.md) · [A2A and MCP interoperability](https://github.com/yash9614/agentic-ai-learning-path/blob/main/07-mcp-integration/A2A-AND-MCP-INTEROPERABILITY.md) · [LangSmith guide](https://github.com/yash9614/agentic-ai-learning-path/blob/main/06-workflows-and-routing/LLM-OBSERVABILITY-TRACING-AND-MONITORING.md)
