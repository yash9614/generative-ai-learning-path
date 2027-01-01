# Project 6 — CrewAI researcher and writer

**Tier: Core.** Starter for [must-do project 6](../../MUST-DO-PROJECTS.md#6-crewai-multi-agent).

A sequential two-agent CrewAI crew. The researcher extracts facts from built-in notes, and the writer receives those facts as task context. Offline mode runs the actual CrewAI `1.15.54` crew with a custom fake LLM, so no fallback simulation is needed. The guide is [CrewAI multi-agent](../../05-Advanced-Projects/CREWAI-MULTI-AGENT.md).

## Run

Run commands from the repository root. Windows PowerShell users can use the same `uv run` commands.

```bash
uv run --extra projects python projects/06-crewai-researcher-writer/crew_app.py
uv run --extra projects pytest projects/06-crewai-researcher-writer -p no:cacheprovider --disable-warnings
make run-project-6
```

`LLM_PROVIDER=offline` is the default and needs no API key. Use `--provider groq` or `--provider openai`, or set `LLM_PROVIDER`. The model id comes from `GROQ_MODEL` or `OPENAI_MODEL`.

```powershell
$env:LLM_PROVIDER = "groq"
uv run --extra projects python projects/06-crewai-researcher-writer/crew_app.py
Remove-Item Env:LLM_PROVIDER
```

On Bash, prefix the command with `LLM_PROVIDER=groq`.

## Expected offline output

```text
Provider: offline
CrewAI version: 1.15.54
Topic: rag
Researcher:
- Retrieval-augmented generation first searches a document collection for relevant passages.
- The retrieved passages are added to the model's prompt as context.
- Citations let the reader check which passages support the answer.
Writer:
Retrieval-augmented generation first searches a document collection for relevant passages. The retrieved passages are added to the model's prompt as context. Citations let the reader check which passages support the answer.
Tasks completed: 2/2
```

## Topics and optional Ollama

```bash
uv run --extra projects python projects/06-crewai-researcher-writer/crew_app.py --topic embeddings
```

[docker-compose.yml](docker-compose.yml) starts an optional local Ollama server. Pull a model, then set `LLM_PROVIDER=ollama` and optionally `OLLAMA_MODEL` (default `llama3.2`):

```bash
docker compose -f projects/06-crewai-researcher-writer/docker-compose.yml up -d
docker compose -f projects/06-crewai-researcher-writer/docker-compose.yml exec ollama ollama pull llama3.2
uv run --extra projects python projects/06-crewai-researcher-writer/crew_app.py --provider ollama
```

## What to measure

- Task success: both the research task and the writing task produce output.
- Handoff: whether the writer retains the researcher's facts and avoids adding unsupported claims.
- LLM calls, latency and cost.

## Results

Latency depends on the machine. Record your own values in the empty row; use the offline row to confirm that the pipeline works, and compare real models on the same inputs.

| Run | Tasks completed | LLM calls | Source facts retained verbatim | Latency (ms) |
| --- | --- | --- | --- | --- |
| Offline baseline — rag | 2/2 | 2 | 3/3 | 37.8 |
| Your run |  |  |  |  |

Offline output is scripted. With a real model, judge whether the writer preserves the meaning rather than requiring verbatim wording.

## Definition of Done

- [ ] The researcher and writer run in order, and the writer uses the researcher's output.
- [ ] Runs offline with no API key, and the tests in this folder pass.
- [ ] Measured the items under "What to measure" and recorded at least one metric in the Results table.
- [ ] No shared global state: each run, session or app instance owns its mutable data.
- [ ] Screenshot saved: the terminal output showing both the research notes and the writer's paragraph.

## Files

[crew_app.py](crew_app.py), [docker-compose.yml](docker-compose.yml), [test_project6.py](test_project6.py)
