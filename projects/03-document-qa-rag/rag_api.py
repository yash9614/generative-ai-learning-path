"""FastAPI service for project 3.

uv run --extra core --extra ui --extra projects uvicorn rag_api:create_app --factory --app-dir projects/03-document-qa-rag --port 8003
"""
from __future__ import annotations

import os
import re
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag import KnowledgeBase, ask

MAX_UPLOAD_BYTES = 100_000
ALLOWED_TYPES = {".txt": {"text/plain"}, ".md": {"text/markdown", "text/plain", "text/x-markdown"}}
SESSION_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal["vector", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    session_id: str | None = Field(default=None, pattern=SESSION_PATTERN)


def save_upload(root: Path, filename: str, content_type: str, data: bytes) -> tuple[Path, str]:
    """Validate an upload and store it under a unique server-generated name."""
    if (not filename or "/" in filename or "\\" in filename or "\x00" in filename
            or filename in {".", ".."}):
        raise HTTPException(status_code=400, detail="Invalid filename")
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Only .txt and .md files are allowed")
    mime = (content_type or "").split(";")[0].strip().lower()
    if mime not in ALLOWED_TYPES[suffix]:
        raise HTTPException(status_code=415, detail="Content type does not match the file type")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is larger than 100000 bytes")
    if not data:
        raise HTTPException(status_code=400, detail="File is empty")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=415, detail="File must be UTF-8 text") from None
    if "\x00" in text or not text.strip():
        raise HTTPException(status_code=400, detail="File must contain readable text")

    base = root.resolve()
    target = (base / f"{uuid4().hex}{suffix}").resolve()
    if target.parent != base:
        raise HTTPException(status_code=400, detail="Invalid upload path")
    with target.open("xb") as handle:
        handle.write(data)
    return target, text


def create_app(provider: str | None = None, kb: KnowledgeBase | None = None) -> FastAPI:
    provider = provider or os.getenv("LLM_PROVIDER", "offline")
    if provider not in {"offline", "groq", "openai"}:
        raise ValueError("LLM_PROVIDER must be offline, groq or openai")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with tempfile.TemporaryDirectory(prefix="rag-uploads-") as tmp:
            store = kb if kb is not None else KnowledgeBase(qdrant_url=os.getenv("QDRANT_URL") or None)
            app.state.kb = store
            app.state.uploads = Path(tmp)
            try:
                yield
            finally:
                store.close()

    app = FastAPI(title="Project 3: hybrid RAG", lifespan=lifespan)

    @app.get("/health")
    def health():
        store = app.state.kb
        return {"status": "ok", "provider": provider,
                "store": "qdrant" if store.client is not None else "memory"}

    @app.post("/ask")
    def post_ask(request: AskRequest):
        return ask(app.state.kb, request.question, provider, request.mode, request.session_id)

    @app.post("/upload", status_code=201)
    def upload(session_id: str = Form(...), file: UploadFile = File(...)):
        if not re.fullmatch(SESSION_PATTERN, session_id):
            raise HTTPException(status_code=422, detail="Invalid session_id")
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        path, text = save_upload(app.state.uploads, file.filename or "", file.content_type or "", data)
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunks = []
        for paragraph in paragraphs:
            for start in range(0, len(paragraph), 1000):
                chunks.append({
                    "id": f"upload-{path.stem}-{len(chunks) + 1}",
                    "source": path.name,
                    "text": paragraph[start:start + 1000],
                    "session": session_id,
                })
        if len(chunks) > 100:
            path.unlink(missing_ok=True)
            raise HTTPException(status_code=413, detail="File contains too many chunks")
        try:
            app.state.kb.add(chunks)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return {"stored_as": path.name, "chunks": [c["id"] for c in chunks], "session_id": session_id}

    return app
