"""FastAPI app for project 1. Run from the repository root:
uv run --extra core --extra ui uvicorn chat_api:create_app --factory --app-dir projects/01-stateful-chatbot-with-memory --port 8001
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict

from fastapi import FastAPI, HTTPException, Path as ApiPath
from pydantic import BaseModel, Field

from chatbot import SessionMemory, chat


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    message: str = Field(min_length=1, max_length=2000)


def create_app(provider: str | None = None, max_sessions: int = 100) -> FastAPI:
    provider = provider or os.getenv("LLM_PROVIDER", "offline")
    if provider not in {"offline", "groq", "openai"}:
        raise ValueError("LLM_PROVIDER must be offline, groq or openai")
    app = FastAPI(title="Project 1: stateful chatbot")
    memory = SessionMemory(max_messages=6)
    order: OrderedDict[str, None] = OrderedDict()
    # Serializes read-reply-write turns so concurrent requests cannot mix histories.
    lock = threading.RLock()
    app.state.memory = memory

    @app.get("/health")
    def health():
        return {"status": "ok", "provider": provider}

    @app.post("/chat")
    def post_chat(request: ChatRequest):
        sid = request.session_id
        with lock:
            if sid not in memory.sessions and len(memory.sessions) >= max_sessions:
                oldest, _ = order.popitem(last=False)
                memory.sessions.pop(oldest, None)
            reply = chat(memory, provider, sid, request.message)
            order[sid] = None
            order.move_to_end(sid)
            return {"session_id": sid, "reply": reply, "stored_messages": len(memory.history(sid))}

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str = ApiPath(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")):
        with lock:
            if session_id not in memory.sessions:
                raise HTTPException(status_code=404, detail="Unknown session")
            return {
                "session_id": session_id,
                "messages": [{"role": m.type, "content": m.content} for m in memory.sessions[session_id]],
            }

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: str = ApiPath(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")):
        with lock:
            memory.sessions.pop(session_id, None)
            order.pop(session_id, None)
            return {"deleted": session_id}

    return app
