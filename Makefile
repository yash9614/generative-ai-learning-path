# Lightweight task runner. On Windows, use the uv commands in docs/INDEX.md#commands.
UV ?= uv
PY := $(UV) run

.PHONY: setup test run-rag run-agent run-stage-03

setup:
	$(UV) sync --extra core --extra rag --extra agents

test:
	$(PY) python starter-templates/smoke_test_imports.py
	$(PY) python starter-templates/07_verify_modern_genai_concepts.py
	$(PY) python examples/hybrid-rag/hybrid_rag.py
	$(PY) python examples/langgraph-hitl-agent/agent.py
	$(PY) python projects/01-stateful-chatbot-with-memory/chatbot.py

run-rag:
	$(UV) run --extra core --extra rag python examples/hybrid-rag/hybrid_rag.py

run-agent:
	$(PY) python examples/langgraph-hitl-agent/agent.py

run-stage-03:
	$(UV) run --extra multimodal python starter-templates/14_multimodal_qdrant_rag.py --self-test
