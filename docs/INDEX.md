# Documentation index

Every guide and practice file in this repository. Start from the [README](../README.md) if you are new here.

## Navigation

- [Unified Learning Map](../UNIFIED-LEARNING-MAP.md) — cross-repo map of courses, notebooks and projects.
- [Progress checklist](../PROGRESS-CHECKLIST.md) — tick off the six stages.
- [Must-do projects](../MUST-DO-PROJECTS.md) — project list in priority order.
- [Must-do project starters](../projects/README.md) — six Core projects and a list of optional extensions.

## Core projects

- [1. Stateful chatbot with memory](../projects/01-stateful-chatbot-with-memory/README.md)
- [2. LangGraph tool-calling agent](../projects/02-langgraph-tool-calling-agent/README.md)
- [3. Document Q&A / RAG](../projects/03-document-qa-rag/README.md)
- [4. LangGraph vector store routing](../projects/04-vector-store-routing/README.md)
- [5. Chat with SQL](../projects/05-chat-with-sql/README.md)
- [6. CrewAI researcher and writer](../projects/06-crewai-researcher-writer/README.md)
- [Shared evaluation helpers](../projects/_shared/eval_utils.py) and [golden-set template](../projects/_shared/golden_template.jsonl)
- [Optional extensions 7–40](../MUST-DO-PROJECTS.md#optional-extensions--projects-740)

## Stages

| Stage | README |
|-------|--------|
| 01 Foundations | [01-Foundations](../01-Foundations/README.md) |
| 02 LangChain basics | [02-LangChain-Basics](../02-LangChain-Basics/README.md) |
| 03 RAG systems | [03-RAG-Systems](../03-RAG-Systems/README.md) |
| 04 Agents and LangGraph | [04-Agents-and-LangGraph](../04-Agents-and-LangGraph/README.md) |
| 05 Advanced projects | [05-Advanced-Projects](../05-Advanced-Projects/README.md) |
| 06 Fine-tuning | [06-Fine-tuning-HuggingFace](../06-Fine-tuning-HuggingFace/README.md) |

## Guides and notebooks

- [Tokenization and LLM APIs](../01-Foundations/TOKENIZATION-AND-LLM-APIS.md)
- [OpenAI API parameters and multimodal](../01-Foundations/OPENAI-API-PARAMETERS-AND-MULTIMODAL.md)
- [OpenAI Responses API vs Chat Completions](../01-Foundations/OPENAI-RESPONSES-API-VS-CHAT-COMPLETIONS.md)
- [Reasoning models and modern architectures](../01-Foundations/REASONING-MODELS-AND-MODERN-ARCHITECTURES.md)
- [Chatbots with memory](../02-LangChain-Basics/chatbots-with-memory.ipynb)
- [Context engineering and guardrails](../02-LangChain-Basics/CONTEXT-ENGINEERING-AND-MODERN-POST-TRAINING.md)
- [RAG learning path](../03-RAG-Systems/RAG-LEARNING-PATH.md)
- [Production RAG guide](../03-RAG-Systems/PRODUCTION-RAG-GUIDE.md)
- [Contextual retrieval and late chunking](../03-RAG-Systems/CONTEXTUAL-RETRIEVAL-AND-LATE-CHUNKING.md)
- [Getting started with LangGraph](../04-Agents-and-LangGraph/getting-started-langgraph.ipynb)
- [LangGraph chatbot with tools](../04-Agents-and-LangGraph/langgraph-chatbot-with-tools.ipynb)
- [LangGraph workflows and checkpointing](../04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md)
- [MCP and A2A](../04-Agents-and-LangGraph/MCP-AND-A2A.md)
- [LLM security](../04-Agents-and-LangGraph/LLM-SECURITY-OWASP-AND-BROWSER-AGENTS.md)
- [EU AI Act essentials](../05-Advanced-Projects/EU-AI-ACT-ESSENTIALS-FOR-GENAI.md)
- [pgvector guide](../03-RAG-Systems/PGVECTOR-GUIDE.md)
- [LangSmith and RAGAS evaluation](../03-RAG-Systems/LANGSMITH-AND-RAGAS-EVALUATION.md)
- [Production RAG, chunking onward](../03-RAG-Systems/PRODUCTION-RAG-GUIDE.md#6-chunking-in-production)
- [LangGraph parallel fan-out and reducers](../04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md#4-parallel-fan-out-and-reducers)
- [OpenAI Agents SDK](../04-Agents-and-LangGraph/OPENAI-AGENTS-SDK.md)
- [CrewAI multi-agent guide](../05-Advanced-Projects/CREWAI-MULTI-AGENT.md)
- [FastAPI deployment with Docker](../05-Advanced-Projects/FASTAPI-DEPLOYMENT-DOCKER.md)
- [Codebasics LangGraph examples](../examples/codebasics-companions/langgraph/)
- [HR Assist skeleton](../examples/codebasics-companions/hr-assist-skeleton/)
- [Travel Assistant skeleton](../examples/codebasics-companions/travel-assistant-skeleton/)
- [Import smoke test](../starter-templates/smoke_test_imports.py)
- [Dependency lock file](../uv.lock)

## Runnable examples

- [Hybrid RAG: BM25, vectors, reranking and citations](../examples/hybrid-rag/README.md)
- [LangGraph agent with tools and human approval](../examples/langgraph-hitl-agent/README.md)
- [Codebasics companion examples](../examples/codebasics-companions/README.md)
- [Starter templates](../starter-templates/README.md)

## Interview and revision

- [Important questions](../IMPORTANT-QUESTIONS.md), including [foundations, tokenization and LLM APIs](../IMPORTANT-QUESTIONS.md#1-foundations-tokenization-llm-apis-multimodal)
- [Target-role interview additions](../INTERVIEW-ADDITIONS-TARGET-ROLES.md) (the former [interview must-answers](../INTERVIEW-MUST-ANSWERS.md) points here)
- [Mock interviews and rubrics](../MOCK-INTERVIEWS-AND-RUBRICS.md)
- [Cheat sheet and decision matrices](../CHEATSHEET-AND-DECISION-MATRICES.md)
- [Architecture diagrams](../ARCHITECTURE-DIAGRAMS.md)
- [Diagrams for target roles](../DIAGRAMS-TARGET-ROLES.md)
- [Model internals appendix](../APPENDIX-MODEL-INTERNALS.md)

## Course notes moved from the old README

**Telusko course coverage** (through Advance LangGraph, November 2026) is reflected in the stage notes and in [agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path) (see its `reference/TELUSKO-SESSION-MAP.md` and `reference/EXTERNAL-SCANNED-RESOURCES.md`).

**Codebasics practical companions** are mapped in [CODEBASICS-PRACTICAL-COMPANIONS.md](../04-Agents-and-LangGraph/CODEBASICS-PRACTICAL-COMPANIONS.md), with adapted examples in [examples/codebasics-companions](../examples/codebasics-companions/README.md).

[Materials project deep dive](../05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md) keeps the remaining reference details: financial news files, OpenAI vs Gemini RAG, Flask upload patterns, and hosted vs local Hugging Face pipelines.

## Setup notes

Dependencies are pinned in [pyproject.toml](../pyproject.toml). The stage extras are listed in the [README setup section](../README.md#setup).

```bash
uv sync --extra core --extra rag --extra agents
uv sync --extra ui
uv sync --extra mcp
uv sync --extra eval
uv sync --extra finetune
uv sync --extra projects
uv sync --all-extras
```

**Model IDs change.** Examples read defaults from `OPENAI_MODEL`, `GROQ_MODEL` and `GEMINI_MODEL`. Check the deprecation pages for [OpenAI](https://developers.openai.com/api/docs/deprecations), [Groq](https://console.groq.com/docs/deprecations) and [Gemini](https://ai.google.dev/gemini-api/docs/deprecations).

## Commands

| Task | make | Windows / without make |
|------|------|------------------------|
| Install the common path | `make setup` | `uv sync --extra core --extra rag --extra agents` |
| Smoke tests and offline checks | `make test` | `uv run python starter-templates/smoke_test_imports.py` |
| Hybrid RAG example | `make run-rag` | `uv run --extra core --extra rag python examples/hybrid-rag/hybrid_rag.py` |
| LangGraph approval agent | `make run-agent` | `uv run python examples/langgraph-hitl-agent/agent.py` |
| Stage 03 offline RAG check | `make run-stage-03` | `uv run --extra multimodal python starter-templates/14_multimodal_qdrant_rag.py --self-test` |
| Core project tests | `make test-projects` | `uv run --extra projects pytest projects -p no:cacheprovider --disable-warnings` |
| Core project 1: Stateful chatbot with memory | `make run-project-1` | `uv run --extra projects python projects/01-stateful-chatbot-with-memory/chatbot.py` |
| Core project 2: LangGraph tool-calling agent | `make run-project-2` | `uv run --extra projects python projects/02-langgraph-tool-calling-agent/tool_agent.py` |
| Core project 3: Document Q&A / RAG | `make run-project-3` | `uv run --extra projects python projects/03-document-qa-rag/rag.py` |
| Core project 4: LangGraph vector store routing | `make run-project-4` | `uv run --extra projects python projects/04-vector-store-routing/router_agent.py` |
| Core project 5: Chat with SQL | `make run-project-5` | `uv run --extra projects python projects/05-chat-with-sql/sql_agent.py` |
| Core project 6: CrewAI researcher and writer | `make run-project-6` | `uv run --extra projects python projects/06-crewai-researcher-writer/crew_app.py` |
| Evaluate project 3 RAG | `make eval-rag` | `uv run --extra projects python projects/03-document-qa-rag/eval.py` |
| Evaluate a running RAG API | — | `uv run --extra projects python projects/03-document-qa-rag/eval.py --url http://localhost:8003` |

GNU Make is not installed on Windows by default. Use the `uv run` column in PowerShell.
