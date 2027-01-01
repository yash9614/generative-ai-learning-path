# Generative AI Learning Path

**A structured, beginner-to-advanced path covering LangChain, RAG, LangGraph agents, Hugging Face, and practical projects.**

This repository arranges course notes into six stages, from tokenization and first LLM API calls through RAG, agents, deployment and fine-tuning. Each stage has guides, runnable examples and interview questions with the answer directly below each question.

## Start here

1. Open [01-Foundations](01-Foundations/README.md).
2. Use the [Unified Learning Map](UNIFIED-LEARNING-MAP.md) to see how the stages connect to external courses.
3. Track progress in the [progress checklist](PROGRESS-CHECKLIST.md).
4. Find every guide, notebook and interview file in the [docs index](docs/INDEX.md).

## How this relates to other repos

| Repo | Use it for |
|------|------------|
| **This repo** | The broad generative AI path: foundations, LangChain, RAG, agents, apps, fine-tuning, and interview practice. |
| [agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path) | Deeper agent work along the Telusko agentic course: LangGraph, ReAct, agentic RAG, human-in-the-loop, workflows and MCP. For LangGraph and MCP depth, that repo is the canonical source; this repo gives the introduction and links onward. |
| [lear_deepintodl](https://github.com/yash9614/lear_deepintodl) | Deep learning foundations: neural networks, PyTorch, CNNs, transformers, and deep-learning interview questions. Study it before this path if those basics are new. |

## Learning path

| Stage | Folder | Focus | Time estimate |
|-------|--------|-------|---------------|
| 1 | [01-Foundations](01-Foundations/README.md) | NLP basics, tokenization, embeddings, transformers, first LLM API calls, responsible AI, Responses API | 1–2 weeks |
| 2 | [02-LangChain-Basics](02-LangChain-Basics/README.md) | Prompt patterns, LCEL, LangChain 1.x, memory, structured output, context engineering | 1 week |
| 3 | [03-RAG-Systems](03-RAG-Systems/README.md) | RAG from simple to production, vector stores, pgvector, queued RAG, evaluation | 1–2 weeks |
| 4 | [04-Agents-and-LangGraph](04-Agents-and-LangGraph/README.md) | Tool calling, LangGraph, human-in-the-loop, MCP, agent security | 1–2 weeks |
| 5 | [05-Advanced-Projects](05-Advanced-Projects/README.md) | App projects, CrewAI, deployment, voice agents, EU AI Act | 1 week |
| 6 | [06-Fine-tuning-HuggingFace](06-Fine-tuning-HuggingFace/README.md) | Hugging Face pipelines, local open models, LoRA and QLoRA | Optional |

## Setup

The common path for stages 01–04:

```bash
uv sync --extra core --extra rag --extra agents
```

| Stage | Extras |
|-------|--------|
| 01 Foundations | `core` |
| 02 LangChain basics | `core` |
| 03 RAG systems | `core`, `rag` (add `multimodal`, `queues` or `parsing` for those guides) |
| 04 Agents and LangGraph | `core`, `agents` (add `mcp` for the MCP demo) |
| 05 Advanced projects | `ui`, `web`, `voice`, `local` as the project needs |
| 06 Fine-tuning | `finetune` |

```bash
uv run python starter-templates/smoke_test_imports.py
```

Copy [starter-templates/.env.example](starter-templates/.env.example) to `.env` and add keys only for real-provider runs. The new examples default to an offline mode. Model IDs change; see the [docs index](docs/INDEX.md#setup-notes).

## Runnable examples and projects

- [Hybrid RAG example](examples/hybrid-rag/README.md) — BM25 plus vectors, reranking and citations, offline by default.
- [LangGraph agent with approval](examples/langgraph-hitl-agent/README.md) — tools, `interrupt` and `Command(resume=...)`.
- [Must-do project starters](projects/README.md) — the first three must-do projects as folders.
- [Makefile](Makefile) — `make setup`, `make test`, `make run-rag`, `make run-agent`. Windows equivalents are listed in the [docs index](docs/INDEX.md#commands).

## More

Guides, notebooks, starter templates, interview questions and mock interviews are listed in the [docs index](docs/INDEX.md).
