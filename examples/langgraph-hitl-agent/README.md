# LangGraph agent with tools and human approval

A LangGraph 1.x agent with two tools. `lookup_order` runs immediately. `request_refund` calls `interrupt()`, which pauses the graph. The checkpointer keeps that paused state, and `Command(resume=...)` continues with the human decision.

```bash
uv run python examples/langgraph-hitl-agent/agent.py
uv run python examples/langgraph-hitl-agent/agent.py --decision no
make run-agent
```

`LLM_PROVIDER` defaults to `offline`, which uses a scripted model and needs no key. Set `groq` or `openai` to use a real model. Add `--interactive` to type the decision.

## Expected offline output

```text
Provider: offline
User: Please refund order A-100.
Paused for approval: Approve a refund of 24.00 USD for order A-100?
Checkpoint saved: next node = ('tools',)
Human decision: yes
Assistant: Refund approved for order A-100.
Recorded refunds: ['A-100']
```

With `--decision no`:

```text
Human decision: no
Assistant: Refund declined for order A-100.
Recorded refunds: none
```

Related: [LangGraph workflows](../../04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md) · [Project 2 starter](../../projects/02-langgraph-tool-calling-agent/README.md)
