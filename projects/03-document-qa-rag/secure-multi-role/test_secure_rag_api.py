"""Offline tests for the secure multi-role RAG exercise."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
from secure_rag_api import CHUNKS, ROLE_ACCESS, create_app  # noqa: E402

PASSWORDS = {
    "fiona": "demo-finance",
    "harry": "demo-hr",
    "erin": "demo-engineering",
    "eli": "demo-employee",
    "casey": "demo-executive",
}
DEPT_OF = {c["id"]: c["dept"] for c in CHUNKS}
QUESTIONS = [
    "expense claims approval budget",
    "paid leave salary bands promotion",
    "production deploys roll back release",
    "office open badge front desk",
]


def client() -> TestClient:
    return TestClient(create_app())


def ask(c: TestClient, user: str, question: str, **extra):
    return c.post("/ask", json={"question": question, "k": 10, **extra},
                  auth=(user, PASSWORDS[user]))


def test_missing_or_wrong_credentials_are_rejected():
    c = client()
    assert c.post("/ask", json={"question": "leave"}).status_code == 401
    assert c.post("/ask", json={"question": "leave"}, auth=("harry", "wrong")).status_code == 401


def test_forged_role_in_body_is_ignored():
    c = client()
    honest = ask(c, "eli", "salary bands promotion").json()
    forged = ask(c, "eli", "salary bands promotion", role="executive").json()
    assert forged["role"] == "employee"
    assert forged["ignored_body_role"] is True
    assert forged["chunks"] == honest["chunks"]
    assert all(DEPT_OF[ch["id"]] == "general" for ch in forged["chunks"])


def test_each_role_never_sees_another_departments_chunks():
    c = client()
    for user, password in PASSWORDS.items():
        role = ask(c, user, "office").json()["role"]
        for question in QUESTIONS:
            body = c.post("/ask", json={"question": question, "k": 10, "role": "executive"},
                          auth=(user, password)).json()
            for chunk in body["chunks"]:
                assert chunk["dept"] in ROLE_ACCESS[role], (role, question, chunk)


def test_roles_still_find_their_own_documents():
    c = client()
    assert any(ch["id"].startswith("hr-") for ch in ask(c, "harry", "paid leave salary").json()["chunks"])
    assert any(ch["id"].startswith("fin-") for ch in ask(c, "fiona", "expense claims budget").json()["chunks"])
    assert any(ch["id"].startswith("eng-") for ch in ask(c, "erin", "deploys roll back").json()["chunks"])
    assert any(ch["id"].startswith("hr-") for ch in ask(c, "casey", "salary bands").json()["chunks"])
    assert ask(c, "eli", "salary bands promotion").json()["chunks"] == []
