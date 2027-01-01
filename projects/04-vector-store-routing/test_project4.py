import io
import json

from langchain_core.messages import AIMessage

import router_agent


def test_routes_to_docs_and_web(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline routing must not call the network")
    monkeypatch.setattr(router_agent.urllib.request, "urlopen", forbidden)
    graph = router_agent.build_graph("offline")
    docs = graph.invoke({"question": "How many days of annual leave do employees receive?"})
    web = graph.invoke({"question": "What is the weather in Delhi today?"})
    assert docs["route"] == "docs" and "[leave]" in docs["answer"]
    assert web["route"] == "web" and "Mock weather" in web["answer"]


def test_routing_evaluation():
    report = router_agent.evaluate("offline")
    assert report["total"] == 13
    assert report["accuracy"] >= 0.75


def test_model_route_and_tavily_request(monkeypatch):
    class FakeModel:
        def invoke(self, prompt):
            return AIMessage(content="web" if prompt.startswith("Choose exactly") else "answer from context")

    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["body"] = json.loads(request.data)
        return io.BytesIO(json.dumps({"results": [{"title": "News", "content": "Sample"}]}).encode())

    monkeypatch.setenv("TAVILY_API_KEY", "test-placeholder")
    monkeypatch.setattr(router_agent.urllib.request, "urlopen", fake_urlopen)
    result = router_agent.build_graph("offline", web="tavily", llm=FakeModel()).invoke({"question": "Latest news?"})
    assert result["route"] == "web"
    assert result["context"] == "News: Sample"
    assert seen["url"] == "https://api.tavily.com/search"
    assert seen["body"]["query"] == "Latest news?"
