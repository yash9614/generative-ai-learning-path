# Project 2 — LangGraph tool-calling agent

Starter for [must-do project 2](../../MUST-DO-PROJECTS.md#2-langgraph-tool-calling-agent). The working code is the shared [LangGraph approval agent](../../examples/langgraph-hitl-agent/agent.py), so this folder does not copy it. That script uses LangGraph 1.x, tools, `interrupt()`, `Command(resume=...)` and an in-memory checkpointer.

```bash
uv run python examples/langgraph-hitl-agent/agent.py
uv run python examples/langgraph-hitl-agent/agent.py --decision no
```

Expected offline output is in the [example README](../../examples/langgraph-hitl-agent/README.md#expected-offline-output). The notebook version is [langgraph-chatbot-with-tools.ipynb](../../04-Agents-and-LangGraph/langgraph-chatbot-with-tools.ipynb).

## Optional Postgres checkpointer

[docker-compose.yml](docker-compose.yml) starts Postgres for a durable checkpointer. The example uses `InMemorySaver`, which is enough to pause and resume in one process.

## What to measure

- Task success rate: refund requests that end in the intended approval or decline.
- Approval correctness: a declined request must not record a refund.
- Resume correctness: the graph continues the same thread after `Command(resume=...)`.
- Latency from the user message to the pause, and from the decision to the final answer.
- Cost per completed task when using a hosted model.
