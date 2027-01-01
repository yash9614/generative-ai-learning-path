# Project 2 — LangGraph tool-calling agent

**Tier: Core.** Starter for [must-do project 2](../../MUST-DO-PROJECTS.md#2-langgraph-tool-calling-agent).

A self-contained LangGraph agent with three tools: `lookup_order`, `convert_currency` and `estimate_delivery`. It stops gracefully after a maximum number of model steps or when LangGraph's recursion limit is reached. For human approval with `interrupt()`, see the separate [LangGraph approval agent](../../examples/langgraph-hitl-agent/README.md). The notebook version is [LangGraph chatbot with tools](../../04-Agents-and-LangGraph/langgraph-chatbot-with-tools.ipynb).

## Run

Run commands from the repository root. Windows PowerShell users can use the same `uv run` commands.

```bash
uv run --extra projects python projects/02-langgraph-tool-calling-agent/tool_agent.py
uv run --extra projects pytest projects/02-langgraph-tool-calling-agent -p no:cacheprovider --disable-warnings
make run-project-2
```

`LLM_PROVIDER=offline` is the default and needs no API key. Use `--provider groq` or `--provider openai`, or set `LLM_PROVIDER`. The model id comes from `GROQ_MODEL` or `OPENAI_MODEL`.

```powershell
$env:LLM_PROVIDER = "groq"
uv run --extra projects python projects/02-langgraph-tool-calling-agent/tool_agent.py
Remove-Item Env:LLM_PROVIDER
```

On Bash, prefix the command with `LLM_PROVIDER=groq`.

## Expected offline output

```text
Provider: offline
--- question ---
User: How much is order A-100 in INR?
Tool lookup_order (success): {"order_id": "A-100", "item": "wireless mouse", "amount_usd": 24.0}
Tool convert_currency (success): 2040.00 INR
Assistant: Order A-100 costs 2040.00 INR.
Status: completed; model steps: 3
--- question ---
User: When will A-200 be delivered?
Tool estimate_delivery (success): 2026-01-15
Assistant: Order A-200 should arrive on 2026-01-15.
Status: completed; model steps: 2
--- question ---
User: Look up order A-999.
Tool lookup_order (error): Error: Unknown order A-999
Assistant: Could not answer: Error: Unknown order A-999
Status: completed; model steps: 2
--- step limit ---
User: How much is order A-100?
Tool lookup_order (success): {"order_id": "A-100", "item": "wireless mouse", "amount_usd": 24.0}
Tool lookup_order (success): {"order_id": "A-100", "item": "wireless mouse", "amount_usd": 24.0}
Assistant: Stopped after 2 model steps without a final answer. Try a simpler question.
Status: step_limit; model steps: 2
--- recursion limit ---
User: How much is order A-100?
Tool lookup_order (success): {"order_id": "A-100", "item": "wireless mouse", "amount_usd": 24.0}
Tool lookup_order (success): {"order_id": "A-100", "item": "wireless mouse", "amount_usd": 24.0}
Assistant: Stopped at the recursion limit of 4. Try a simpler question.
Status: recursion_limit; model steps: 2
```

## Options and optional Postgres

```bash
uv run --extra projects python projects/02-langgraph-tool-calling-agent/tool_agent.py --question "How much is order A-200 in EUR?" --max-steps 5
```

## Optional Postgres checkpointer

[docker-compose.yml](docker-compose.yml) starts Postgres if you add a durable checkpointer. The current script creates a fresh graph for every run and does not need the database.

## What to measure

- Task success rate: questions that end in the intended answer.
- Tool-call success: successful tool calls divided by all tool calls.
- Model steps per question, and whether looping runs stop at the limit.
- Latency and token cost per question.

## Results

Latency depends on the machine. Record your own values in the empty row; use the offline row to confirm that the pipeline works, and compare real models on the same inputs.

| Run | Task success | Tool-call success | Model steps | Limit checks | Avg latency (ms) |
| --- | --- | --- | --- | --- | --- |
| Offline baseline | 3/3 (including the expected unknown-order error) | 3/4 | 3, 2, 2 | Step limit and recursion limit both stopped | 2.961 |
| Your run |  |  |  |  |  |

The unknown-order request intentionally causes one tool error. Currency rates are fixed samples.

## Definition of Done

- [ ] The agent uses at least two tools, passes tool errors back to the model, and returns a controlled message when it reaches either limit.
- [ ] Runs offline with no API key, and the tests in this folder pass.
- [ ] Measured the items under "What to measure" and recorded at least one metric in the Results table.
- [ ] No shared global state: each run, session or app instance owns its mutable data.
- [ ] Screenshot saved: the terminal showing a two-tool answer, the delivery lookup, and both graceful limit messages.

## Files

[docker-compose.yml](docker-compose.yml), [test_project2.py](test_project2.py), [tool_agent.py](tool_agent.py)
