# Project 1 — Stateful chatbot with memory

**Tier: Core.** Starter for [must-do project 1](../../MUST-DO-PROJECTS.md#1-stateful-chatbot-with-memory).

A chatbot that keeps a separate, trimmed history for each session. `chatbot.py` runs the terminal demo, and `chat_api.py` exposes the same behavior through FastAPI. The notebook version is [chatbots with memory](../../02-LangChain-Basics/chatbots-with-memory.ipynb).

## Run

Run commands from the repository root. Windows PowerShell users can use the same `uv run` commands.

```bash
uv run --extra projects python projects/01-stateful-chatbot-with-memory/chatbot.py
uv run --extra projects pytest projects/01-stateful-chatbot-with-memory -p no:cacheprovider --disable-warnings
make run-project-1
```

`LLM_PROVIDER=offline` is the default and needs no API key. Use `--provider groq` or `--provider openai`, or set `LLM_PROVIDER`. The model id comes from `GROQ_MODEL` or `OPENAI_MODEL`.

```powershell
$env:LLM_PROVIDER = "groq"
uv run --extra projects python projects/01-stateful-chatbot-with-memory/chatbot.py
Remove-Item Env:LLM_PROVIDER
```

On Bash, prefix the command with `LLM_PROVIDER=groq`.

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

## FastAPI app

```bash
uv run --extra projects uvicorn chat_api:create_app --factory --app-dir projects/01-stateful-chatbot-with-memory --port 8001
```

Open http://localhost:8001/docs and try `POST /chat` with `{"session_id": "alex", "message": "My name is Alex."}`. `GET /sessions/alex` shows that session's history, and `DELETE /sessions/alex` removes it.

## Optional Postgres

[docker-compose.yml](docker-compose.yml) starts Postgres if you later store sessions outside the process. The script and API keep memory in Python and do not need the database.

```bash
docker compose -f projects/01-stateful-chatbot-with-memory/docker-compose.yml up -d
```

## What to measure

- Session isolation: a question in one session must not reveal another session's facts.
- Memory after trimming: whether an earlier fact is still available after the six-message history limit.
- Latency per turn, and token cost if you use a hosted model.
- Task success: the share of follow-up questions that correctly use an earlier turn.

## Results

Latency depends on the machine. Record your own values in the empty row; use the offline row to confirm that the pipeline works, and compare real models on the same inputs.

| Run | Session isolation | Follow-up questions correct | Avg API latency (ms) | Cost |
| --- | --- | --- | --- | --- |
| Offline baseline | 2/2 sessions isolated | 2/2 | 5.063 | 0 (offline) |
| Your run |  |  |  |  |

Latency was measured through the FastAPI test client.

## Definition of Done

- [ ] Each session remembers its own earlier messages, and the API and tests show that two sessions remain isolated. Old messages are trimmed.
- [ ] Runs offline with no API key, and the tests in this folder pass.
- [ ] Measured the items under "What to measure" and recorded at least one metric in the Results table.
- [ ] No shared global state: each run, session or app instance owns its mutable data.
- [ ] Screenshot saved: the Swagger page or two API responses showing different recall answers for Alex and Sam, plus the passing session-isolation tests.

## Safe by default

Keep history in an object owned by the application, keyed by user and session, rather than in a module-level list. Limit history length, delete sessions when they end, and derive the user id from authentication before exposing the service to multiple users.

```python
class SessionStore:
    """Create one store per application and pass it where needed."""

    def __init__(self, max_messages: int = 10):
        self.sessions = {}
        self.max_messages = max_messages

    def add(self, user_id: str, session_id: str, message: str) -> list[str]:
        # user_id must come from the authenticated user.
        history = self.sessions.setdefault((user_id, session_id), [])
        history.append(message)
        del history[:-self.max_messages]
        return list(history)
```

The implementation is in `chat_api.py`: each call to `create_app()` owns its memory, a lock serializes turns, and the least recently used session is removed after 100 sessions.

Session ids are supplied by the client for this local demo. Add authentication before allowing multiple users to access the service.

## Files

[chat_api.py](chat_api.py), [chatbot.py](chatbot.py), [docker-compose.yml](docker-compose.yml), [test_project1.py](test_project1.py)
