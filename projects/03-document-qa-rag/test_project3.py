from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from eval_utils import load_jsonl
from rag import DOCUMENTS, MODES, KnowledgeBase
from rag_api import MAX_UPLOAD_BYTES, create_app, save_upload


def test_ask_returns_answer_and_citations():
    with TestClient(create_app("offline")) as client:
        assert client.get("/health").json()["store"] == "memory"
        response = client.post("/ask", json={"question": "How do I reset a password?"})
        assert response.status_code == 200
        body = response.json()
        assert body["sources"][0]["id"] == "account-1"
        assert "[account-1]" in body["answer"]
        assert client.post("/ask", json={"question": ""}).status_code == 422


def test_uploads_get_unique_names_and_remain_private_to_session():
    app = create_app("offline")
    with TestClient(app) as client:
        names = []
        for _ in range(2):
            response = client.post(
                "/upload",
                data={"session_id": "alex"},
                files={"file": ("notes.txt", b"The zebrafish observatory opens on Tuesdays.", "text/plain")},
            )
            assert response.status_code == 201, response.text
            names.append(response.json()["stored_as"])
            upload_dir = app.state.uploads
        assert names[0] != names[1] and "notes.txt" not in names
        assert sorted(p.name for p in upload_dir.iterdir()) == sorted(names)
        own = client.post("/ask", json={"question": "zebrafish observatory", "session_id": "alex"}).json()
        other = client.post("/ask", json={"question": "zebrafish observatory", "session_id": "sam"}).json()
        anonymous = client.post("/ask", json={"question": "zebrafish observatory"}).json()
        assert "zebrafish" in own["answer"]
        assert all(not s["id"].startswith("upload-") for s in other["sources"] + anonymous["sources"])
    assert not upload_dir.exists()


@pytest.mark.parametrize("name,content,mime,status", [
    ("../escape.txt", b"hello", "text/plain", 400),
    ("folder/escape.txt", b"hello", "text/plain", 400),
    ("script.exe", b"hello", "application/octet-stream", 415),
    ("notes.txt", b"hello", "image/png", 415),
    ("notes.txt", b"x" * (MAX_UPLOAD_BYTES + 1), "text/plain", 413),
    ("notes.txt", b"\xff\xfe", "text/plain", 415),
    ("notes.txt", b"", "text/plain", 400),
])
def test_unsafe_uploads_are_rejected(name, content, mime, status):
    app = create_app("offline")
    with TestClient(app) as client:
        response = client.post("/upload", data={"session_id": "alex"}, files={"file": (name, content, mime)})
        assert response.status_code == status, response.text
        assert list(app.state.uploads.iterdir()) == []


def test_windows_traversal_is_rejected(tmp_path: Path):
    with pytest.raises(HTTPException) as exc:
        save_upload(tmp_path, "..\\escape.txt", "text/plain", b"hello")
    assert exc.value.status_code == 400


def test_golden_set_and_qdrant_local_store():
    golden = load_jsonl(Path(__file__).with_name("golden.jsonl"))
    assert 10 <= len(golden) <= 20
    ids = {d["id"] for d in DOCUMENTS}
    assert all(set(g["relevant_doc_ids"]) <= ids for g in golden)

    from qdrant_client import QdrantClient
    client = QdrantClient(":memory:")
    kb = KnowledgeBase(qdrant_client=client)
    try:
        kb.add([{"id": "private-1", "source": "private.txt", "text": "zebrafish observatory", "session": "alex"}])
        for mode in MODES:
            assert kb.retrieve("reset password", mode=mode)[0]["id"] == "account-1"
        assert kb.retrieve("zebrafish observatory", session="alex")[0]["id"] == "private-1"
        assert all(d["id"] != "private-1" for d in kb.retrieve("zebrafish observatory", session="sam"))
    finally:
        kb.close()
        client.close()
