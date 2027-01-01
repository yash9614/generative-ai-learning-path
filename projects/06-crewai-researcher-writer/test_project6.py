from importlib.metadata import version

from crew_app import NOTES, run


def test_researcher_passes_context_to_writer(monkeypatch):
    import socket

    def deny(*args, **kwargs):
        raise AssertionError("Offline crew attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", deny)
    result = run("rag", "offline")
    assert result["tasks_completed"] == 2
    assert result["llm_calls"] == 2
    assert result["facts_retained"] == 3
    assert version("crewai") == "1.15.54"


def test_separate_runs_keep_their_own_topic():
    first = run("rag")
    second = run("embeddings")
    third = run("rag")
    assert second["final"] == " ".join(NOTES["embeddings"])
    assert first["final"] == third["final"] == " ".join(NOTES["rag"])
