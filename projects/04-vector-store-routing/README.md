# Project 4 — LangGraph vector store routing

**Tier: Core.** Starter for [must-do project 4](../../MUST-DO-PROJECTS.md#4-langgraph--vector-store-routing).

A LangGraph graph classifies each question, then searches either a local handbook store (`docs`) or the web (`web`). Offline mode uses keyword routing and mocked web search. With a real model, the model chooses the route and writes the answer. Web search remains mocked unless you pass `--web auto` (Tavily when `TAVILY_API_KEY` is set) or `--web tavily` (Tavily required). The routing evaluation always uses mocked search.

## Run

Run commands from the repository root. Windows PowerShell users can use the same `uv run` commands.

```bash
uv run --extra projects python projects/04-vector-store-routing/router_agent.py
uv run --extra projects pytest projects/04-vector-store-routing -p no:cacheprovider --disable-warnings
make run-project-4
```

`LLM_PROVIDER=offline` is the default and needs no API key. Use `--provider groq` or `--provider openai`, or set `LLM_PROVIDER`. The model id comes from `GROQ_MODEL` or `OPENAI_MODEL`.

```powershell
$env:LLM_PROVIDER = "groq"
uv run --extra projects python projects/04-vector-store-routing/router_agent.py
Remove-Item Env:LLM_PROVIDER
```

On Bash, prefix the command with `LLM_PROVIDER=groq`.

## Expected offline output

```text
Provider: offline
Question: How many days of annual leave do employees receive?
Route: docs
Answer: [leave] Employees receive 20 days of annual leave. Request leave from your manager at least one week ahead.
Question: What is the weather in Delhi today?
Route: web
Answer: Mock weather: Delhi is sunny and 24 degrees Celsius.
[ok] expected=docs actual=docs | How many days of annual leave do employees receive?
[ok] expected=docs actual=docs | When must I submit expense claims?
[ok] expected=docs actual=docs | How much is reimbursed for meals during business travel?
[ok] expected=docs actual=docs | How many days per week may I work remotely?
[ok] expected=docs actual=docs | What are the core collaboration hours?
[ok] expected=docs actual=docs | How often should I change my company password?
[ok] expected=docs actual=docs | Who do I tell about a lost laptop?
[ok] expected=web actual=web | What is the latest news about Mars exploration?
[ok] expected=web actual=web | What is the weather in Delhi today?
[ok] expected=web actual=web | Who won the cricket match yesterday?
[ok] expected=web actual=web | What is the current stock price?
[ok] expected=web actual=web | What is the capital of Australia?
[MISS] expected=docs actual=web | How much vacation time do new hires get?
Routing accuracy: 12/13 = 0.923
```

## Options

```bash
uv run --extra projects python projects/04-vector-store-routing/router_agent.py --eval-only
uv run --extra projects python projects/04-vector-store-routing/router_agent.py --query "What is the capital of Australia?"
uv run --extra projects python projects/04-vector-store-routing/router_agent.py --web auto --query "What is the latest news about Mars?"
```

No Docker service is needed: the local store is in memory.

## Handbook retrieval evaluation

[golden.jsonl](golden.jsonl) contains 10 handbook questions. This separate evaluation always runs offline and counts a miss if the question is routed to the web.

```bash
uv run --extra projects python projects/04-vector-store-routing/router_agent.py --retrieval-eval
```

```text
Provider: offline
Offline handbook retrieval: {"questions": 10, "hit@3": 0.9, "mrr": 0.9}
```

| Run | Questions | Hit@3 | MRR |
| --- | --- | --- | --- |
| Offline baseline | 10 | 0.900 | 0.900 |
| Your run | | | |

## What to measure

- Routing accuracy on the labelled questions, including paraphrases and questions that mix handbook terms with current events.
- Whether the selected branch returns relevant context.
- Latency and cost per question.

## Results

Latency depends on the machine. Record your own values in the empty row; use the offline row to confirm that the pipeline works, and compare real models on the same inputs.

| Run | Routing accuracy | Docs route | Web route | Avg latency (ms) |
| --- | --- | --- | --- | --- |
| Offline baseline | 12/13 = 0.923 | 7/8 | 5/5 | 1.046 |
| Your run |  |  |  |  |

The offline router misses the paraphrase "How much vacation time do new hires get?" because it does not contain the handbook word "leave".

## Definition of Done

- [ ] Handbook questions go to the local store, other questions go to web search, and the routing evaluation prints its accuracy.
- [ ] Runs offline with no API key, and the tests in this folder pass.
- [ ] Measured the items under "What to measure" and recorded at least one metric in the Results table.
- [ ] Evaluate a golden set of 10–20 items and record at least Hit@3 or groundedness/faithfulness.
- [ ] No shared global state: each run, session or app instance owns its mutable data.
- [ ] Screenshot saved: the terminal showing one answer from each route and the routing accuracy, including any misrouted question.

## Files

[golden.jsonl](golden.jsonl), [router_agent.py](router_agent.py), [test_project4.py](test_project4.py)
