# Lightweight task runner. On Windows, use the uv commands in docs/INDEX.md#commands.
UV ?= uv
PY := $(UV) run

.PHONY: setup test run-rag run-agent run-stage-03 run-project-1 run-project-2 run-project-3 run-project-4 run-project-5 run-project-6 eval-rag test-projects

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

test-projects:
	$(UV) run --extra projects pytest projects -p no:cacheprovider --disable-warnings

run-project-1:
	$(UV) run --extra projects python projects/01-stateful-chatbot-with-memory/chatbot.py

run-project-2:
	$(UV) run --extra projects python projects/02-langgraph-tool-calling-agent/tool_agent.py

run-project-3:
	$(UV) run --extra projects python projects/03-document-qa-rag/rag.py

run-project-4:
	$(UV) run --extra projects python projects/04-vector-store-routing/router_agent.py

run-project-5:
	$(UV) run --extra projects python projects/05-chat-with-sql/sql_agent.py

run-project-6:
	$(UV) run --extra projects python projects/06-crewai-researcher-writer/crew_app.py

eval-rag:
	$(UV) run --extra projects python projects/03-document-qa-rag/eval.py
