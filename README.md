# Generative AI Learning Path

**A structured, beginner-to-advanced path covering LangChain, RAG, LangGraph Agents, Hugging Face, and practical projects.**

This repository rearranges high-value course materials into a clear learning journey. The original dump is left untouched. Focus on understanding concepts, running the notebooks, and completing the highlighted must-do projects.

**Telusko course coverage** (through Advance LangGraph Nov 2026) is reflected in the stage notes below and in the companion [agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path) (see its `reference/TELUSKO-SESSION-MAP.md` and `reference/EXTERNAL-SCANNED-RESOURCES.md`).

**Codebasics practical companions** (progressive LangGraph notebooks, CrewAI crash course, MCP exercise, project patterns) are mapped in [04-Agents-and-LangGraph/CODEBASICS-PRACTICAL-COMPANIONS.md](04-Agents-and-LangGraph/CODEBASICS-PRACTICAL-COMPANIONS.md) with adapted examples in [`examples/codebasics-companions/`](examples/codebasics-companions/README.md).

---

## 🚀 Unified Learning Map (Start Here for Cross-Repo Compass)

**[UNIFIED-LEARNING-MAP.md](UNIFIED-LEARNING-MAP.md)** — Single reference synthesizing high-signal resources from sunnysavita10 (Full-Stack Bootcamp + Generative-AI-Indepth), CampusX (langgraph-tutorials, chatbot-in-langgraph, langchain-models), and complementary materials. Includes direct links to exact notebooks and folders for every major task and project.

---

## ❓ Important Interview & Practice Questions

**[IMPORTANT-QUESTIONS.md](IMPORTANT-QUESTIONS.md)** — Master question bank with crisp answers, trade-offs, and practical gotchas covering foundations & tokenization, responsible AI (bias, privacy, environmental impact and intellectual property), prompt engineering, RAG & queued RAG, agents & LangGraph, memory, voice agents, local serving, Hugging Face, and full-stack AI system design.

---

## 🧭 Cheat Sheet & Decision Matrices

**[CHEATSHEET-AND-DECISION-MATRICES.md](CHEATSHEET-AND-DECISION-MATRICES.md)** — prompting vs RAG vs fine-tuning, vector store selection, chunking/retrieval settings, memory strategies, model serving & quantization, agent patterns, sync/async/queue/streaming, UI choices, generation parameters, and a production pitfalls checklist.

---

## 🧰 Starter Templates, Diagrams & Mock Interviews

- **[starter-templates/](starter-templates/README.md)** — 14 numbered Python starters (plus MCP examples), including starters for fine-tuning, evaluation, guardrails and multimodal RAG, as well as these first six adapted from the reference projects: LCEL RAG with Chroma persistence & citations, safe FastAPI PDF → Q&A → CSV service, Chainlit per-session chatbot, Telegram per-chat bot, LlamaIndex persisted query engine, and a QLoRA fine-tuning template, plus a placeholder [`.env.example`](starter-templates/.env.example) and an [import smoke test](starter-templates/smoke_test_imports.py) that needs no API keys.
- **[INTERVIEW-ADDITIONS-TARGET-ROLES.md](INTERVIEW-ADDITIONS-TARGET-ROLES.md)** — 40 target-role interview questions, each followed by a short answer (the former [INTERVIEW-MUST-ANSWERS.md](INTERVIEW-MUST-ANSWERS.md) points here).
- **[MUST-DO-PROJECTS.md](MUST-DO-PROJECTS.md)** — project list with what to learn and what to deliver.
- **[examples/codebasics-companions/](examples/codebasics-companions/README.md)** — adapted LangGraph progressive examples (01–06 + HITL), MCP server, HR Assist and Travel Assistant skeletons from Codebasics materials.
- **[ARCHITECTURE-DIAGRAMS.md](ARCHITECTURE-DIAGRAMS.md)** — Mermaid diagrams for RAG ingestion vs query, queued RAG, LlamaIndex internals, app request lifecycles, agents, memory layers, QLoRA and voice agents.
- **[MOCK-INTERVIEWS-AND-RUBRICS.md](MOCK-INTERVIEWS-AND-RUBRICS.md)** — four timed mock interview tracks (A–D; D covers LangGraph, MCP and behavioral) with scoring rubrics, strong vs weak answers and follow-up probes.
- **[05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md](05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md)** — remaining reference details: financial news files & metadata, OpenAI vs Gemini RAG, Flask upload patterns, refine prompts & token budgets, Telegram lifecycle, hosted vs local HF pipelines.

---

## How to Use This Repo

1. Follow the numbered folders in order.
2. Read each section’s `README.md` before diving into notebooks.
3. Set up a virtual environment and install requirements as you go. Prefer `uv` (as used in the Telusko course).
4. Use environment variables (`.env`) for all API keys — never hardcode them.
5. Complete the **Must-Do Projects** listed at the bottom and in [MUST-DO-PROJECTS.md](MUST-DO-PROJECTS.md).
6. Use the [Unified Learning Map](UNIFIED-LEARNING-MAP.md) as your external navigation compass.
7. Revise with **[IMPORTANT-QUESTIONS.md](IMPORTANT-QUESTIONS.md)** — interview & practice questions with answers for every stage, including debugging scenarios.
8. Use **[CHEATSHEET-AND-DECISION-MATRICES.md](CHEATSHEET-AND-DECISION-MATRICES.md)** for quick decisions (RAG vs fine-tuning, vector stores, memory, serving, pitfalls).
9. Build from the **[starter templates](starter-templates/README.md)** and the **[Codebasics companions](04-Agents-and-LangGraph/CODEBASICS-PRACTICAL-COMPANIONS.md)**, then test yourself with the **[mock interviews](MOCK-INTERVIEWS-AND-RUBRICS.md)**.

### Recommended Setup
Dependencies are pinned in [`pyproject.toml`](pyproject.toml) with [`uv.lock`](uv.lock). `uv sync` installs the core stack (LangChain 1.x, LangGraph, checkpointers); add extras per stage:

```bash
uv sync --extra core --extra rag        # model providers + RAG (stages 01-03)
uv sync --extra ui                     # FastAPI, Chainlit, Telegram (stage 05)
uv sync --extra agents --extra mcp     # CrewAI, OpenAI Agents SDK, MCP demo (mcp pinned to 1.30.0)
uv sync --extra eval                   # RAGAS
uv sync --extra finetune               # stage 06 (GPU recommended)
uv sync --extra gemini --extra voice   # Gemini, and voice with Realtime speech
uv sync --extra integrations --extra queues --extra local --extra web   # other guide integrations
uv sync --all-extras                   # everything except the separately installed DeepEval and Docling

uv run python starter-templates/smoke_test_imports.py   # missing extras show as "skipped (install extra X)"

# Without uv: pip install the pinned packages listed for each extra in pyproject.toml
```

**Model IDs change.** Providers retire hosted models regularly, and the code in this repo was checked in January 2027. Starters and notebook examples read default model IDs from environment variables such as `OPENAI_MODEL`, `GROQ_MODEL` and `GEMINI_MODEL`; see [starter-templates/.env.example](starter-templates/.env.example). Before running or updating an example, check the deprecation pages for [OpenAI](https://developers.openai.com/api/docs/deprecations), [Groq](https://console.groq.com/docs/deprecations) and [Gemini](https://ai.google.dev/gemini-api/docs/deprecations). The historical reference descriptions keep the original model names and are labelled as historical.

Create a `.env` file:
```
OPENAI_API_KEY=sk-...
GROQ_API_KEY=your_key_here
GOOGLE_API_KEY=your_google_api_key_here
HUGGINGFACEHUB_API_TOKEN=your_token_here
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_TRACING=true
# (LANGCHAIN_API_KEY / LANGCHAIN_TRACING_V2 are legacy aliases for the LANGSMITH_* names)
```

---

## Learning Path Overview

| Stage | Folder | Focus | Time Estimate |
|-------|--------|-------|---------------|
| 1 | `01-Foundations` | NLP basics, **tokenization**, embeddings, RNNs, transformers, first LLM API calls (OpenAI-compatible APIs, multimodal input), [responsible AI](IMPORTANT-QUESTIONS.md#1-foundations-tokenization-llm-apis-multimodal), [Responses API](01-Foundations/OPENAI-RESPONSES-API-VS-CHAT-COMPLETIONS.md) | 1–2 weeks |
| 2 | `02-LangChain-Basics` | Prompt patterns, LCEL & Runnables, LangChain 1.x packages, memory, Pydantic structured output, context engineering | 1 week |
| 3 | `03-RAG-Systems` | Simple → production RAG (hybrid, rerank, eval), vector stores (Chroma, FAISS, Qdrant, Pinecone, Weaviate, **pgvector**), LlamaIndex, queued RAG, LangSmith + RAGAS evaluation — see the [RAG Learning Path](03-RAG-Systems/RAG-LEARNING-PATH.md) | 1–2 weeks · Guides: [Production RAG §6–11](03-RAG-Systems/PRODUCTION-RAG-GUIDE.md#6-chunking-in-production), [pgvector](03-RAG-Systems/PGVECTOR-GUIDE.md), [LangSmith + RAGAS](03-RAG-Systems/LANGSMITH-AND-RAGAS-EVALUATION.md), [Contextual retrieval & late chunking](03-RAG-Systems/CONTEXTUAL-RETRIEVAL-AND-LATE-CHUNKING.md) |
| 4 | `04-Agents-and-LangGraph` | Tool calling, LangGraph state, reducers, parallel fan-out, `Send`, subgraphs, interrupts/HITL, checkpointing, streaming, LangChain agents & middleware, memory (mem0), MCP & A2A, OpenAI Agents SDK | 1–2 weeks · Guides: [LangGraph §4–10](04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md#4-parallel-fan-out-and-reducers), [MCP & A2A](04-Agents-and-LangGraph/MCP-AND-A2A.md), [Codebasics companions](04-Agents-and-LangGraph/CODEBASICS-PRACTICAL-COMPANIONS.md), [OpenAI Agents SDK](04-Agents-and-LangGraph/OPENAI-AGENTS-SDK.md), [LLM security](04-Agents-and-LangGraph/LLM-SECURITY-OWASP-AND-BROWSER-AGENTS.md) |
| 5 | `05-Advanced-Projects` | App projects (interview question creator, Chainlit, Telegram), CrewAI multi-agent guide, FastAPI deployment with Docker + pgvector; voice agents and local serving | 1 week · Guides: [CrewAI](05-Advanced-Projects/CREWAI-MULTI-AGENT.md), [FastAPI + Docker](05-Advanced-Projects/FASTAPI-DEPLOYMENT-DOCKER.md), [EU AI Act](05-Advanced-Projects/EU-AI-ACT-ESSENTIALS-FOR-GENAI.md) |
| 6 | `06-Fine-tuning-HuggingFace` | HF pipelines (multimodal), running open/quantized models locally, LoRA/QLoRA fine-tuning | Optional (appendix for app roles) |

---

## Must-Do Projects (Priority Order)

These give the highest learning ROI. Complete them in order.

1. **Stateful Chatbot with Memory** ([02-LangChain-Basics/chatbots-with-memory.ipynb](02-LangChain-Basics/chatbots-with-memory.ipynb))
2. **LangGraph Tool-Calling Agent** ([04-Agents-and-LangGraph/langgraph-chatbot-with-tools.ipynb](04-Agents-and-LangGraph/langgraph-chatbot-with-tools.ipynb))
   - **Hands-on companion track:** Work through the adapted Codebasics LangGraph examples in [`examples/codebasics-companions/langgraph/`](examples/codebasics-companions/langgraph/) (01_simple_graph → 02_conditional → 04_tool_call → 05_tool_agent → 06_memory → 08_HITL).
3. **Conversational / Production RAG over Documents** (see `03-RAG-Systems/PRODUCTION-RAG-GUIDE.md`)
4. **LangGraph + Vector Store Routing**
5. **Chat with SQL**
6. **CrewAI Multi-Agent System**

Optional starter projects: extend the [HR Assist](examples/codebasics-companions/hr-assist-skeleton/) or [Travel Assistant](examples/codebasics-companions/travel-assistant-skeleton/) skeletons into demoable apps.

---


Happy learning! Start with `01-Foundations/README.md`.
