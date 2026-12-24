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
