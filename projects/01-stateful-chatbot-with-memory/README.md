# Project 1 — Stateful chatbot with memory

Minimal script for [must-do project 1](../../MUST-DO-PROJECTS.md#1-stateful-chatbot-with-memory). The script is [chatbot.py](chatbot.py). It keeps a separate history for each `session_id` and trims old messages. The notebook version is [chatbots-with-memory.ipynb](../../02-LangChain-Basics/chatbots-with-memory.ipynb).

```bash
uv run --extra core python projects/01-stateful-chatbot-with-memory/chatbot.py
```

`LLM_PROVIDER=offline` is the default. Use `groq` or `openai` for a real model.

## Expected offline output

```text
Provider: offline
[alex] You: My name is Alex and I am studying RAG.
[alex] Bot: Noted (1 user message(s) in this session): My name is Alex and I am studying RAG.
[sam] You: My name is Sam.
[sam] Bot: Noted (1 user message(s) in this session): My name is Sam.
[alex] You: What did I say earlier?
[alex] Bot: Earlier you said: My name is Alex and I am studying RAG.
[sam] You: What did I say earlier?
[sam] Bot: Earlier you said: My name is Sam.
Stored messages: alex=4, sam=4
```

## Optional Postgres

[docker-compose.yml](docker-compose.yml) starts Postgres if you later store sessions outside the process. The script itself keeps memory in Python and does not need the database.

```bash
docker compose -f projects/01-stateful-chatbot-with-memory/docker-compose.yml up -d
```

## What to measure

- Session isolation: a question in one `session_id` must not reveal another session's facts.
- Memory after trimming: whether an earlier fact is still available after the history limit is reached.
- Latency per turn, and token cost if you use a hosted model.
- Task success: the share of follow-up questions that correctly use an earlier turn.
