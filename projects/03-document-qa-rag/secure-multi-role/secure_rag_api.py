"""Secure multi-role RAG exercise: a small FastAPI service that runs offline.

The caller's identity comes from HTTP Basic authentication. The role is looked up
on the server, and retrieval only searches chunks that the role may read.
A "role" field in the request body is ignored.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections import Counter

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel

# Demo accounts only. Passwords are stored as salted PBKDF2 hashes, never in plain text.
# In a real service these would live in an identity provider or a database.
_SALT = b"secure-multi-role-demo"


def _hash(password: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), _SALT, 100_000).hex()


# username -> (password hash, role). The role is never taken from the client.
USERS: dict[str, tuple[str, str]] = {
    "fiona": (_hash("demo-finance"), "finance"),
    "harry": (_hash("demo-hr"), "hr"),
    "erin": (_hash("demo-engineering"), "engineering"),
    "eli": (_hash("demo-employee"), "employee"),
    "casey": (_hash("demo-executive"), "executive"),
}

# Which department tags each role may read. "general" is readable by everyone.
ROLE_ACCESS: dict[str, set[str]] = {
    "finance": {"finance", "general"},
    "hr": {"hr", "general"},
    "engineering": {"engineering", "general"},
    "employee": {"general"},
    "executive": {"finance", "hr", "engineering", "general"},
}

CHUNKS: list[dict[str, str]] = [
    {"id": "gen-1", "dept": "general", "text": "The office is open from 9 am to 6 pm on weekdays."},
    {"id": "gen-2", "dept": "general", "text": "Report a lost badge to the front desk on the ground floor."},
    {"id": "fin-1", "dept": "finance", "text": "Expense claims above 500 need finance approval before payment."},
    {"id": "fin-2", "dept": "finance", "text": "The quarterly budget review closes on the last Friday of the quarter."},
    {"id": "hr-1", "dept": "hr", "text": "Employees receive 18 days of paid leave each year."},
    {"id": "hr-2", "dept": "hr", "text": "Salary bands and promotion criteria are listed in the HR compensation guide."},
    {"id": "eng-1", "dept": "engineering", "text": "Production deploys run on Tuesday and Thursday after the test suite passes."},
    {"id": "eng-2", "dept": "engineering", "text": "Roll back a deploy with the release tool if error rates rise."},
]


class AskRequest(BaseModel):
    question: str
    role: str | None = None  # Accepted but never trusted.
    k: int = 3


def _tokens(text: str) -> Counter:
    return Counter(re.findall(r"[a-z0-9]+", text.lower()))


def retrieve(question: str, role: str, k: int = 3) -> list[dict[str, str]]:
    """Filter by the role first, then rank the allowed chunks by word overlap."""
    allowed = ROLE_ACCESS[role]
    query = _tokens(question)
    scored = []
    for chunk in CHUNKS:
        if chunk["dept"] not in allowed:
            continue
        overlap = sum((query & _tokens(chunk["text"])).values())
        scored.append((overlap, chunk))
    scored.sort(key=lambda item: (-item[0], item[1]["id"]))
    return [chunk for overlap, chunk in scored[:k] if overlap > 0]


def create_app() -> FastAPI:
    app = FastAPI(title="Secure multi-role RAG exercise")
    security = HTTPBasic()

    def current_user(credentials: HTTPBasicCredentials = Depends(security)) -> dict[str, str]:
        record = USERS.get(credentials.username)
        if record is None or not hmac.compare_digest(record[0], _hash(credentials.password)):
            raise HTTPException(status_code=401, detail="Sign-in failed",
                                headers={"WWW-Authenticate": "Basic"})
        return {"username": credentials.username, "role": record[1]}

    @app.post("/ask")
    def ask(body: AskRequest, user: dict[str, str] = Depends(current_user)) -> dict:
        role = user["role"]  # Server-side lookup; body.role is deliberately unused.
        chunks = retrieve(body.question, role, max(1, min(body.k, 10)))
        if not chunks:
            answer = "No document you are allowed to read answers this question."
        else:
            answer = " ".join(f"{c['text']} [{c['id']}]" for c in chunks)
        return {
            "username": user["username"],
            "role": role,
            "ignored_body_role": body.role is not None and body.role != role,
            "chunks": [{"id": c["id"], "dept": c["dept"]} for c in chunks],
            "answer": answer,
        }

    return app


app = create_app()
