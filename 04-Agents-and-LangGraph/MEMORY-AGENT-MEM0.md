# Long-Term Memory Agent with mem0 (Qdrant + Neo4j)

> Source inspiration: `full-stack-ai-with-python/mem_agent` (`mem.py`, `docker-compose.yml`) from the reference repo [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/full-stack-ai-with-python). Credentials from the reference are **not** reproduced — use environment variables.

## Safe by default

For optional project 10: apply these checks when extending the guide.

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

---

## Why a Memory Layer?

| Memory type | Scope | Typical implementation |
|-------------|-------|------------------------|
| **Conversation history** | One session | Message list / LangChain message history |
| **Short-term (thread) memory** | One thread across restarts | LangGraph checkpointer (`thread_id`) |
| **Long-term memory** | Across sessions, per user | Memory store: extract facts → embed → retrieve relevant facts (mem0, LangGraph Store) |

Sending the whole history every turn gets expensive and eventually exceeds the context window. A memory layer **extracts durable facts** ("user likes pizza", "user is learning GenAI") and retrieves only the **relevant** ones for each new query.

---

## Architecture

```
User message
   │
   ├─► mem0.search(query, user_id) ──► relevant memories (vector search in Qdrant, relations in Neo4j)
   │                                         │
   ▼                                         ▼
System prompt: "Here is the context about the user: <memories>"  + user message ──► LLM ──► reply
                                                                                   │
                                                     mem0.add(user + assistant messages, user_id)
                                                     (LLM extracts/updates facts → stores them)
```

---

## Setup

```bash
uv add mem0ai openai python-dotenv qdrant-client
docker compose up -d        # Qdrant on 6333 (from mem_agent/docker-compose.yml)
```

`.env`
```
OPENAI_API_KEY=your_key_here
NEO4J_URL=neo4j+s://<your-instance>.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password_here
```

---

## Code

```python
import os, json
from dotenv import load_dotenv
from mem0 import Memory
from openai import OpenAI

load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
client = OpenAI()

config = {
    "version": "v1.1",
    "embedder": {
        "provider": "openai",
        "config": {"api_key": os.getenv("OPENAI_API_KEY"), "model": "text-embedding-3-small"},
    },
    "llm": {   # used by mem0 to extract/update facts from conversations
        "provider": "openai",
        "config": {"api_key": os.getenv("OPENAI_API_KEY"), "model": OPENAI_MODEL},
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {"host": "localhost", "port": 6333},
    },
    # Optional: graph memory for relationships between entities
    # "graph_store": {
    #     "provider": "neo4j",
    #     "config": {
    #         "url": os.getenv("NEO4J_URL"),
    #         "username": os.getenv("NEO4J_USERNAME"),
    #         "password": os.getenv("NEO4J_PASSWORD"),
    #     },
    # },
}

mem_client = Memory.from_config(config)
USER_ID = "ron"

while True:
    user_query = input("> ")

    # 1. Retrieve relevant memories for this user
    search_memory = mem_client.search(query=user_query, user_id=USER_ID)
    memories = [
        f"ID: {m.get('id')}\nMemory: {m.get('memory')}"
        for m in search_memory.get("results", [])
    ]

    # 2. Put them in the system prompt
    system_prompt = f"""
    You are a helpful assistant with memory about the user.
    Here is the context about the user:
    {json.dumps(memories)}
    """

    # 3. Generate the reply
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query},
        ],
    )
    ai_response = response.choices[0].message.content
    print("AI:", ai_response)

    # 4. Store the interaction so mem0 can update memories
    mem_client.add(
        user_id=USER_ID,
        messages=[
            {"role": "user", "content": user_query},
            {"role": "assistant", "content": ai_response},
        ],
    )
    print("Memory has been saved...")
```

> mem0's API and return shapes have changed across versions (the reference pins `mem0ai==0.1.116`). If `search` returns a list instead of `{"results": [...]}`, adjust accordingly and check the installed version's docs.

---

## Key Lessons & Gotchas
- **`user_id` scopes memory.** Use a different ID per user; never mix users' memories.
- **Search before answering, add after answering.** Retrieval personalizes the reply; adding lets mem0 learn from the new turn.
- **mem0 uses an LLM internally** to decide what to remember, update, or delete — that adds latency and cost to `add`.
- **Vector store vs graph store:** vectors find semantically similar memories; the graph captures relationships (user → likes → pizza). Graph memory is optional.
- **Privacy:** memories contain personal data. Provide deletion (`delete`/`delete_all`), avoid storing secrets, and secure DB credentials with env vars.
- **Memory ≠ RAG over documents**, but both are "retrieve relevant context → inject into prompt". Memory retrieves *user facts*; RAG retrieves *knowledge*.

---

## Practice
1. Tell the agent facts about yourself, restart the script, and ask a question that needs those facts.
2. Print retrieved memories each turn and see which ones are selected.
3. Try two `user_id`s and confirm isolation.
4. Compare with LangGraph checkpointing: what does each remember?

## Important Questions
See [IMPORTANT-QUESTIONS.md → Memory](../IMPORTANT-QUESTIONS.md#5-memory-enabled-agents).

**Back to:** [04-Agents-and-LangGraph](README.md)

## Memory-Augmented RAG Starter

[Starter 09](../starter-templates/09_memory_augmented_rag.py) is a small, dependency-light alternative to mem0 for learning the moving parts:

| Memory | Scope | Storage in the starter |
|--------|-------|------------------------|
| Short-term | Recent turns of one session | SQLite, last 6 messages |
| Long-term | Facts saved with `Remember: ...` | SQLite, per user |
| Semantic | Earlier interactions found by similarity | SQLite with stored vectors |
| Knowledge base | Domain documents with citations | In-memory vector store |

All memory types survive a restart, are isolated per `user_id`, and can be deleted per user. It uses LangChain 1.x LCEL, Groq `openai/gpt-oss-20b` and local Hugging Face embeddings; `--offline` and `--self-test` use a fake chat model and hashed embeddings.

Inspired by [Assignment-06](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Assignment-06-memory_augmented_rag_assignment) in Sunny Savita's bootcamp; implemented independently.
