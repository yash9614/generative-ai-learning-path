from fastapi.testclient import TestClient

from chat_api import create_app


def test_two_sessions_stay_isolated():
    client = TestClient(create_app("offline"))
    client.post("/chat", json={"session_id": "alex", "message": "My name is Alex."}).raise_for_status()
    client.post("/chat", json={"session_id": "sam", "message": "My name is Sam."}).raise_for_status()
    alex = client.post("/chat", json={"session_id": "alex", "message": "What did I say earlier?"}).json()
    sam = client.post("/chat", json={"session_id": "sam", "message": "What did I say earlier?"}).json()
    assert alex["reply"] == "Earlier you said: My name is Alex."
    assert sam["reply"] == "Earlier you said: My name is Sam."
    assert "Sam" not in client.get("/sessions/alex").text
    assert "Alex" not in client.get("/sessions/sam").text


def test_app_instances_do_not_share_state():
    first = TestClient(create_app("offline"))
    second = TestClient(create_app("offline"))
    first.post("/chat", json={"session_id": "a", "message": "hello"})
    assert second.get("/sessions/a").status_code == 404


def test_history_trimming_deletion_and_limits():
    client = TestClient(create_app("offline", max_sessions=2))
    for i in range(5):
        result = client.post("/chat", json={"session_id": "a", "message": f"message {i}"}).json()
    assert result["stored_messages"] == 6
    client.post("/chat", json={"session_id": "b", "message": "hello"})
    client.post("/chat", json={"session_id": "c", "message": "hello"})
    assert client.get("/sessions/a").status_code == 404
    client.delete("/sessions/b")
    assert client.get("/sessions/b").status_code == 404
    assert client.post("/chat", json={"session_id": "../bad", "message": "hi"}).status_code == 422
    assert client.post("/chat", json={"session_id": "a", "message": ""}).status_code == 422
