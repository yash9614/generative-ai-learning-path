# FastAPI Deployment with Docker: RAG API + pgvector

> Deployment guide for serving a RAG app as an API. Files live in [deployment/](deployment/): `rag_api.py`, `Dockerfile`, `docker-compose.yml`, `requirements.txt`, `.dockerignore`. Pairs with [pgvector Guide](../03-RAG-Systems/PGVECTOR-GUIDE.md) and [starter 02](../starter-templates/02_fastapi_pdf_qa_csv.py).

The API was tested locally against PostgreSQL 17 + pgvector with a fake chat model (ingest → ask → sources). Docker itself was not available in the test environment, so build the images once on your machine before relying on them.

---

## 1. Architecture

```mermaid
flowchart LR
    C[Client] -->|HTTP| A[FastAPI container<br/>rag_api]
    A -->|embed locally<br/>MiniLM| A
    A -->|vector search| P[(pgvector container<br/>Postgres 17)]
    A -->|chat completion| G[Groq API<br/>open-weight model]
    P --- V[(volume: pgdata)]
```

## 2. The API

```python
"""Small RAG API: FastAPI + pgvector (langchain-postgres) + Groq.

Environment:
    PG_CONNECTION   e.g. postgresql+psycopg://postgres:postgres@db:5432/rag
    GROQ_API_KEY    Groq API key
Run:
    uvicorn rag_api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="RAG API", version="1.0.0")


class IngestRequest(BaseModel):
    texts: list[str] = Field(min_length=1)
    source: str = "manual"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=4, ge=1, le=20)


@lru_cache(maxsize=1)
def get_store():
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_postgres import PGVector

    return PGVector(
        embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"),
        collection_name="rag_api",
        connection=os.environ["PG_CONNECTION"],
        embedding_length=384,
        use_jsonb=True,
    )


@lru_cache(maxsize=1)
def get_llm():
    from langchain_groq import ChatGroq

    return ChatGroq(model="openai/gpt-oss-20b", temperature=0)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(req: IngestRequest):
    from langchain_core.documents import Document

    docs = [Document(page_content=t, metadata={"source": req.source}) for t in req.texts if t.strip()]
    if not docs:
        raise HTTPException(400, "No non-empty texts")
    ids = get_store().add_documents(docs)
    return {"indexed": len(ids)}


@app.post("/ask")
def ask(req: AskRequest):
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    docs = get_store().similarity_search(req.question, k=req.k)
    context = "\n\n".join(f"[{d.metadata.get('source', 'unknown')}] {d.page_content}" for d in docs)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer only from the context. If missing, say you don't know. Cite sources.\n\n{context}"),
        ("human", "{question}"),
    ])
    chain = prompt | get_llm() | StrOutputParser()
    answer = chain.invoke({"context": context, "question": req.question})
    return {"answer": answer, "sources": [d.metadata for d in docs]}
```

Endpoints:

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness check for Docker / load balancer |
| POST | `/ingest` | Index texts with metadata into pgvector |
| POST | `/ask` | Retrieve top-k chunks, answer with Groq, return sources |

## 3. Dockerfile

```dockerfile
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the embedding model so the container starts without network access to the Hub
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY rag_api.py .

# Run as a non-root user
RUN useradd --create-home appuser && chown -R appuser /app /models
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "rag_api:app", "--host", "0.0.0.0", "--port", "8000"]
```

Practices: slim base image, dependency layer cached separately from code, model pre-downloaded, non-root user, health check.

## 4. docker-compose: API + pgvector

```yaml
services:
  db:
    image: pgvector/pgvector:pg17
    environment:
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:-postgres}
      POSTGRES_DB: rag
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres -d rag"]
      interval: 5s
      timeout: 5s
      retries: 10

  api:
    build: .
    environment:
      PG_CONNECTION: postgresql+psycopg://postgres:${POSTGRES_PASSWORD:-postgres}@db:5432/rag
      GROQ_API_KEY: ${GROQ_API_KEY}
    ports:
      - "8000:8000"
    depends_on:
      db:
        condition: service_healthy

volumes:
  pgdata:
```

```bash
cd 05-Advanced-Projects/deployment
export GROQ_API_KEY=your_key_here        # or put it in a local .env file (never commit it)
docker compose up --build

curl -X POST localhost:8000/ingest -H 'content-type: application/json' \\
  -d '{"texts": ["pgvector adds vector search to PostgreSQL."], "source": "notes"}'
curl -X POST localhost:8000/ask -H 'content-type: application/json' \\
  -d '{"question": "What does pgvector add?"}'
```

## 5. Production Checklist

- **Config & secrets:** environment variables or a secret manager; never bake keys into images.
- **Validation:** Pydantic request models with length limits (as above).
- **Health checks:** separate liveness (`/health`) and readiness (DB reachable) in larger systems.
- **Async / background jobs:** long ingestion belongs in a background worker/queue (see [Qdrant RAG & Async Queue](../03-RAG-Systems/QDRANT-RAG-AND-ASYNC-QUEUE.md)).
- **Streaming:** stream tokens with `StreamingResponse` / Server-Sent Events for chat UIs.
- **Observability:** tracing (LangSmith), structured logs, latency and error metrics.
- **Security:** authentication, rate limits, tenant filters on retrieval, treat retrieved text as untrusted.
- **Scaling:** multiple uvicorn/gunicorn workers behind a load balancer; Postgres connection pooling.
- **Pin versions** in `requirements.txt` for reproducible builds.

## Practice
1. Run the compose stack and call `/ingest` and `/ask`.
2. Add a `/ready` endpoint that checks the database connection.
3. Add streaming responses for `/ask`.

**Back to:** [05-Advanced-Projects](README.md) · [Main README](../README.md)

