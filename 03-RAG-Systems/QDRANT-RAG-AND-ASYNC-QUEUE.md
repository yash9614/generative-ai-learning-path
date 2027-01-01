# RAG with Qdrant + Async Queued RAG (FastAPI + RQ)

> Source inspiration: `full-stack-ai-with-python/rag` (`index.py`, `chat.py`, `docker-compose.yml`) and `rag_queue` (`server.py`, `queues/worker.py`, `client/rq_client.py`, `main.py`) from the reference repo [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/full-stack-ai-with-python). Combine this with [PRODUCTION-RAG-GUIDE.md](PRODUCTION-RAG-GUIDE.md) for hybrid search, reranking, and evaluation.

## Safe by default

For optional projects 8, 38: apply these checks when extending the guide.

Reject client filenames that contain path components. Save uploads under a unique server-generated name, verify that the resolved path stays inside the upload directory, and enforce a size limit and an allowlist of extensions, content types and file signatures. Delete temporary files when the job finishes. The example below accepts PDFs; for text or audio, change the allowlist and check the matching signature or encoding.

```python
from pathlib import Path, PurePosixPath
from uuid import uuid4

ALLOWED = {".pdf": "application/pdf"}  # extend for other document types
MAX_BYTES = 5_000_000

def save_pdf(root: Path, filename: str, content_type: str, stream) -> Path:
    if not filename or any(c in filename for c in ("/", chr(92), chr(0))):
        raise ValueError("Invalid filename")
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix not in ALLOWED or content_type != ALLOWED[suffix]:
        raise ValueError("File type is not allowed")
    data = stream.read(MAX_BYTES + 1)
    if not data or len(data) > MAX_BYTES:
        raise ValueError("File is empty or too large")
    if not data.startswith(b"%PDF-"):
        raise ValueError("File content is not a PDF")
    base = root.resolve()
    target = (base / f"{uuid4().hex}{suffix}").resolve()
    if target.parent != base:
        raise ValueError("Upload path escapes the upload directory")
    with target.open("xb") as handle:
        handle.write(data)
    return target
```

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

## Part A — Two-Phase RAG: Indexing vs Querying

A practical RAG app is split into two programs:

```
INDEXING (offline, run when documents change)
PDF ──► PyPDFLoader ──► RecursiveCharacterTextSplitter ──► Embeddings ──► Qdrant collection

QUERYING (online, every user question)
Question ──► Embed ──► similarity_search in Qdrant ──► Build context (text + page + source)
         ──► System prompt "answer only from context, cite page" ──► LLM ──► Answer
```

### Run Qdrant locally
```yaml
# docker-compose.yml
services:
  vector-db:
    image: qdrant/qdrant
    ports:
      - 6333:6333
```
```bash
docker compose up -d
uv add langchain-community langchain-text-splitters langchain-openai langchain-qdrant pypdf python-dotenv
```

### Phase 1 — Indexing (`index.py`)
```python
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore

load_dotenv()

pdf_path = Path(__file__).parent / "nodejs.pdf"

docs = PyPDFLoader(file_path=pdf_path).load()          # one Document per page (+ metadata)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=400,
)
chunks = splitter.split_documents(documents=docs)      # metadata (page, source) is preserved

embedding_model = OpenAIEmbeddings(model="text-embedding-3-large")

QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embedding_model,
    url="http://localhost:6333",
    collection_name="learning_rag",
)
print("Indexing of documents done....")
```

### Phase 2 — Querying (`chat.py`)
```python
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from openai import OpenAI

import os
load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
openai_client = OpenAI()

embedding_model = OpenAIEmbeddings(model="text-embedding-3-large")

vector_db = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning_rag",
    embedding=embedding_model,      # must be the SAME model used at indexing time
)

user_query = input("Ask something: ")
search_results = vector_db.similarity_search(query=user_query)

context = "\n\n\n".join(
    f"Page Content: {r.page_content}\nPage Number: {r.metadata['page_label']}\nFile Location: {r.metadata['source']}"
    for r in search_results
)

SYSTEM_PROMPT = f"""
You are a helpful AI Assistant who answers the user query based on the available context
retrieved from a PDF file along with page_contents and page number.

You should only answer the user based on the following context and navigate the user
to open the right page number to know more.

Context:
{context}
"""

response = openai_client.chat.completions.create(
    model=OPENAI_MODEL,
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ],
)
print("AI:", response.choices[0].message.content)
```

### Key lessons
- **Separate indexing from querying.** Re-embedding the whole PDF on every question is slow and costly.
- **Same embedding model** for indexing and querying — vectors from different models are not comparable.
- **Metadata = citations.** `PyPDFLoader` stores `page`/`page_label` and `source`; putting them in the context lets the model point the user to the right page.
- **Grounding instruction.** "Only answer based on the context" reduces hallucination; add "say you don't know" for missing answers.
- **Chunk overlap** (here 400 of 1000) avoids losing meaning at boundaries, at the cost of more stored chunks.
- `from_documents` creates the collection; `from_existing_collection` connects to it later.

---

## Part B — Async / Queued RAG with FastAPI + RQ + Redis (Valkey)

LLM + retrieval calls can take several seconds. If the API handles them **synchronously**, each request occupies a server worker until the LLM finishes, which limits throughput. The reference `rag_queue` moves the heavy work to **background workers** using a **job queue**.

```
Client ──POST /chat?query=...──► FastAPI ──enqueue(process_query, query)──► Redis/Valkey queue
         ◄── { status: queued, job_id } ──┘                                      │
                                                                                ▼
                                                                     RQ Worker(s): retrieve → LLM
                                                                                │
Client ──GET /job-status?job_id=...──► FastAPI ──fetch_job(job_id)──► result ◄───┘
```

### Components
| File | Role |
|------|------|
| `docker-compose.yml` | Runs **Valkey** (Redis-compatible) on port 6379 as the queue broker |
| `client/rq_client.py` | Creates the RQ `Queue` connected to Redis/Valkey |
| `server.py` | FastAPI app: `POST /chat` enqueues, `GET /job-status` returns the result |
| `queues/worker.py` | `process_query(query)`: the RAG retrieval + generation logic |
| `main.py` | Starts uvicorn on port 8000 |

```yaml
# docker-compose.yml
services:
  valkey:
    image: valkey/valkey
    ports:
      - 6379:6379
```

```bash
docker compose up -d                              # Valkey + Qdrant
uv add fastapi uvicorn rq redis
rq worker --with-scheduler                        # run from the project root, in another terminal
uvicorn server:app --port 8000                    # (or: python main.py)
```

### Queue client
```python
# client/rq_client.py
from redis import Redis
from rq import Queue

queue = Queue(connection=Redis(host="localhost", port=6379))
```

### API server
```python
# server.py
from fastapi import FastAPI, Query, HTTPException
from client.rq_client import queue
from queues.worker import process_query

app = FastAPI()

@app.get("/")
def root():
    return {"status": "Server is up and running"}

@app.post("/chat")
def chat(query: str = Query(..., description="The chat query of user")):
    job = queue.enqueue(process_query, query)
    return {"status": "queued", "job_id": job.id}

@app.get("/job-status")
def get_result(job_id: str = Query(..., description="Job ID")):
    job = queue.fetch_job(job_id=job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown or expired job_id")
    return {
        "status": job.get_status(),          # queued | started | finished | failed
        "result": job.return_value(),        # None until finished
    }
```

### Worker (RAG logic)
```python
# queues/worker.py
from dotenv import load_dotenv
from openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore

import os
load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
openai_client = OpenAI()
embedding_model = OpenAIEmbeddings(model="text-embedding-3-large")

vector_db = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning_rag",
    embedding=embedding_model,
)

def process_query(query: str):
    results = vector_db.similarity_search(query=query)
    context = "\n\n\n".join(
        f"Page Content: {r.page_content}\nPage Number: {r.metadata['page_label']}\nFile Location: {r.metadata['source']}"
        for r in results
    )
    system_prompt = f"""
    You are a helpful AI Assistant who answers user queries based on the context retrieved
    from a PDF file along with page content and page number. Only answer from the context
    and point the user to the right page number to know more.

    Context:
    {context}
    """
    response = openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
    )
    return response.choices[0].message.content
```

### Reference-code gotchas (worth knowing for interviews)
- In the reference, `process_query` is declared `async def`. RQ calls jobs as normal functions, so an `async def` job returns a **coroutine object** instead of the answer. Keep worker jobs as plain `def` (or run the coroutine with `asyncio.run` inside a sync wrapper).
- The reference `/job-status` calls `job.return_value()` without checking whether the job exists or has finished → `AttributeError` on unknown IDs and `null` while still running. Return the job **status** and handle missing jobs (as above).
- RQ workers must be able to **import** the job function by its module path, so start the worker from the right directory/package.
- Job results expire after RQ's `result_ttl` — clients should poll within that window or results should be persisted elsewhere.
- The reference uses relative imports (`from .server import app`) in `main.py`; run it as a package (`python -m rag_queue.main`) or use absolute imports.

### Design trade-offs
| Approach | Pros | Cons |
|----------|------|------|
| Synchronous API | Simple, immediate answer | Ties up request handlers; timeouts under load |
| Async (`async def` endpoints) | Handles many concurrent I/O waits in one process | Still keeps the HTTP connection open for the whole LLM call |
| **Queue + workers (RQ)** | API responds instantly; scale workers independently; retries; survives traffic spikes | Extra infra (Redis); client must poll or use callbacks/websockets; results are not streamed easily |

Client patterns for queued jobs: **polling** `/job-status`, **webhooks**, **WebSockets/SSE** for completion notifications. For token-by-token UX, streaming (SSE) from a synchronous/async endpoint is usually better than a queue.

---

## Practice
1. Index a PDF of your choice into Qdrant and answer questions with page citations.
2. Change `chunk_size`/`chunk_overlap` and observe retrieval quality.
3. Wrap the query path in FastAPI, then convert it to the queued version with RQ + Valkey and poll `/job-status`.
4. Add hybrid search / reranking from the production guide on top.

## Important Questions
See [IMPORTANT-QUESTIONS.md → RAG](../IMPORTANT-QUESTIONS.md#3-rag-systems--queued-rag).

**Back to:** [03-RAG-Systems](README.md)

## Multimodal Records in Local Qdrant

[Starter 14](../starter-templates/14_multimodal_qdrant_rag.py) keeps text, table and image-caption records in one in-memory Qdrant collection. It searches with `query_points`, applies the tenant filter inside the query, and replaces a document's points on re-ingestion. The capstone checklist is [Must-Do Project 38](../MUST-DO-PROJECTS.md#38-multimodal-rag-capstone-local-qdrant).
