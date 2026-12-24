# Generative AI Learning Path

**A structured, beginner-to-advanced path covering LangChain, RAG, LangGraph Agents, Hugging Face, and practical projects.**

This repository rearranges high-value course materials into a clear learning journey. The original dump is left untouched. Focus on understanding concepts, running the notebooks, and completing the highlighted must-do projects.

**Telusko course coverage** (through Advance LangGraph Nov 2026) is reflected in the stage notes below and in the companion [agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path) (see its `reference/TELUSKO-SESSION-MAP.md` and `reference/EXTERNAL-SCANNED-RESOURCES.md`).

---

## 🚀 Unified Learning Map (Start Here for Cross-Repo Compass)

**[UNIFIED-LEARNING-MAP.md](UNIFIED-LEARNING-MAP.md)** — Single reference synthesizing high-signal resources from sunnysavita10 (Full-Stack Bootcamp + Generative-AI-Indepth), CampusX (langgraph-tutorials, chatbot-in-langgraph, langchain-models), and complementary materials. Includes direct links to exact notebooks and folders for every major task and project.

---

## ❓ Important Interview & Practice Questions

**[IMPORTANT-QUESTIONS.md](IMPORTANT-QUESTIONS.md)** — Master question bank with crisp answers, trade-offs, and practical gotchas covering foundations & tokenization, prompt engineering, RAG & queued RAG, agents & LangGraph, memory, voice agents, local serving, Hugging Face, and full-stack AI system design.

---

## 🧭 Cheat Sheet & Decision Matrices

**[CHEATSHEET-AND-DECISION-MATRICES.md](CHEATSHEET-AND-DECISION-MATRICES.md)** — prompting vs RAG vs fine-tuning, vector store selection, chunking/retrieval settings, memory strategies, model serving & quantization, agent patterns, sync/async/queue/streaming, UI choices, generation parameters, and a production pitfalls checklist.

---

## 🧰 Starter Templates, Diagrams & Mock Interviews

- **[starter-templates/](starter-templates/README.md)** — six runnable-style Python starters adapted from the reference projects: LCEL RAG with Chroma persistence & citations, safe FastAPI PDF → Q&A → CSV service, Chainlit per-session chatbot, Telegram per-chat bot, LlamaIndex persisted query engine, and a QLoRA fine-tuning template, plus a placeholder [`.env.example`](starter-templates/.env.example).
- **[ARCHITECTURE-DIAGRAMS.md](ARCHITECTURE-DIAGRAMS.md)** — Mermaid diagrams for RAG ingestion vs query, queued RAG, LlamaIndex internals, app request lifecycles, agents, memory layers, QLoRA and voice agents.
- **[MOCK-INTERVIEWS-AND-RUBRICS.md](MOCK-INTERVIEWS-AND-RUBRICS.md)** — three timed mock interview tracks with scoring rubrics, strong vs weak answers and follow-up probes.
- **[05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md](05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md)** — remaining reference details: financial news files & metadata, OpenAI vs Gemini RAG, Flask upload patterns, refine prompts & token budgets, Telegram lifecycle, hosted vs local HF pipelines.

---

## How to Use This Repo

1. Follow the numbered folders in order.
2. Read each section’s `README.md` before diving into notebooks.
3. Set up a virtual environment and install requirements as you go. Prefer `uv` (as used in the Telusko course).
4. Use environment variables (`.env`) for all API keys — never hardcode them.
5. Complete the **Must-Do Projects** listed at the bottom and in `MUST-DO-PROJECTS.md`.
6. Use the [Unified Learning Map](UNIFIED-LEARNING-MAP.md) as your external navigation compass.
7. Revise with **[IMPORTANT-QUESTIONS.md](IMPORTANT-QUESTIONS.md)** — interview & practice questions with answers for every stage, including debugging scenarios.
8. Use **[CHEATSHEET-AND-DECISION-MATRICES.md](CHEATSHEET-AND-DECISION-MATRICES.md)** for quick decisions (RAG vs fine-tuning, vector stores, memory, serving, pitfalls).
9. Build from the **[starter templates](starter-templates/README.md)** and test yourself with the **[mock interviews](MOCK-INTERVIEWS-AND-RUBRICS.md)**.

### Recommended Setup
```bash
# Prefer uv
uv init
uv add langchain langchain-openai langgraph chromadb python-dotenv

# Or classic venv
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install langchain langchain-openai langchain-community langgraph chromadb
```

Create a `.env` file:
```
OPENAI_API_KEY=sk-...
GROQ_API_KEY=your_key_here
HUGGINGFACEHUB_API_TOKEN=your_token_here
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_TRACING=true
# (LANGCHAIN_API_KEY / LANGCHAIN_TRACING_V2 are legacy aliases for the LANGSMITH_* names)
```

---

## Learning Path Overview

| Stage | Folder | Focus | Time Estimate |
|-------|--------|-------|---------------|
| 1 | `01-Foundations` | NLP basics, **tokenization**, embeddings, RNNs, transformers, first LLM API calls (OpenAI-compatible APIs, multimodal input) | 1–2 weeks |
| 2 | `02-LangChain-Basics` | Prompt patterns, LCEL & Runnables, LangChain 1.x packages, memory, Pydantic structured output, context engineering | 1 week |
| 3 | `03-RAG-Systems` | Simple → production RAG (hybrid, rerank, eval), vector stores (Chroma, FAISS, Qdrant, Pinecone, Weaviate, **pgvector**), LlamaIndex, queued RAG, LangSmith + RAGAS evaluation — see the [RAG Learning Path](03-RAG-Systems/RAG-LEARNING-PATH.md) | 1–2 weeks |
| 4 | `04-Agents-and-LangGraph` | Tool calling, LangGraph state, reducers, parallel fan-out, `Send`, subgraphs, interrupts/HITL, checkpointing, streaming, LangChain agents & middleware, memory (mem0), MCP & A2A, OpenAI Agents SDK | 1–2 weeks |
| 5 | `05-Advanced-Projects` | App projects (interview question creator, Chainlit, Telegram), CrewAI multi-agent guide, FastAPI deployment with Docker + pgvector; voice agents and local serving | 1 week |
| 6 | `06-Fine-tuning-HuggingFace` | HF pipelines (multimodal), running open/quantized models locally, LoRA/QLoRA fine-tuning | Optional (appendix for app roles) |

---

## Must-Do Projects (Priority Order)

These give the highest learning ROI. Complete them in order.

1. **Stateful Chatbot with Memory** (`02-LangChain-Basics/chatbots-with-memory.ipynb`)
2. **LangGraph Tool-Calling Agent** (`04-Agents-and-LangGraph/langgraph-chatbot-with-tools.ipynb`)
3. **Conversational / Production RAG over Documents** (see `03-RAG-Systems/PRODUCTION-RAG-GUIDE.md`)
4. **LangGraph + Vector Store Routing**
5. **Chat with SQL**
6. **CrewAI Multi-Agent System**

---

## Key Concepts You Will Master

- OpenAI API (chat + structured output) and LangChain wrappers
- LCEL for composable chains
- Message history and session management
- Embeddings, vector stores, and retrieval
- Hybrid search (dense + sparse) + Reciprocal Rank Fusion
- Cross-encoder reranking
- Query transformation and citations
- RAG evaluation (Hit@K + LLM-as-judge / RAGAS)
- Tool calling and function calling
- LangGraph state graphs, nodes, edges, reducers, subgraphs, Commands
- Human-in-the-loop interrupts and checkpointers
- Agent patterns (ReAct, routing, multi-agent)
- Prompt engineering for reliability (zero-shot, few-shot, CoT, persona, structured outputs)
- Tokenization and token counting
- Multimodal (image) inputs
- Vector DBs (Qdrant) and async/queued RAG with FastAPI + RQ
- Long-term memory agents (mem0)
- Voice agents (STT → LLM → TTS) and local LLM serving (Ollama + FastAPI)
- LangChain chains, sequential chains, and memory types
- Vector store choices (FAISS, Chroma, Pinecone, Weaviate, Qdrant) and LlamaIndex
- Open models: local inference, quantization (GGUF), chat templates
- Fine-tuning with LoRA / QLoRA

---

## Full-Stack AI with Python — Reference Materials

Practical, code-first materials adapted from [Nrish_Karik_SataDience/full-stack-ai-with-python](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/full-stack-ai-with-python):

| Reference folder | Topic | Where it lives here |
|------------------|-------|---------------------|
| `01_tokenization`, `hello_world`, `image` | Tokenization, first LLM calls, Gemini via OpenAI-compatible API, image input | [01-Foundations/TOKENIZATION-AND-LLM-APIS.md](01-Foundations/TOKENIZATION-AND-LLM-APIS.md) |
| `prompts` | Zero-shot, few-shot, CoT, persona, prompt styles, structured output | [02-LangChain-Basics/PROMPT-ENGINEERING-PATTERNS.md](02-LangChain-Basics/PROMPT-ENGINEERING-PATTERNS.md) |
| `rag`, `rag_queue` | Qdrant RAG with citations, FastAPI + RQ queued RAG | [03-RAG-Systems/QDRANT-RAG-AND-ASYNC-QUEUE.md](03-RAG-Systems/QDRANT-RAG-AND-ASYNC-QUEUE.md) |
| `langraph_learn` | LangGraph state, conditional edges, MongoDB checkpointing | [04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md](04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md) |
| `weather_agent` | CoT + tool-calling agent from scratch | [04-Agents-and-LangGraph/COT-TOOL-AGENT.md](04-Agents-and-LangGraph/COT-TOOL-AGENT.md) |
| `mem_agent` | Long-term memory agent with mem0 | [04-Agents-and-LangGraph/MEMORY-AGENT-MEM0.md](04-Agents-and-LangGraph/MEMORY-AGENT-MEM0.md) |
| `voice_agent`, `ollama_fastapi`, `todo_app` | Voice agents, local LLM serving, front-end UI | [05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md](05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md) |
| `hf_basic` | Hugging Face multimodal pipeline | [06-Fine-tuning-HuggingFace/HF-PIPELINE-BASICS.md](06-Fine-tuning-HuggingFace/HF-PIPELINE-BASICS.md) |

All examples use environment variables for keys — no secrets were copied from the reference.

---

## Generative AI Mastery — Reference Materials

Additional materials adapted from [Nrish_Karik_SataDience/generative-ai-mastery/Materials](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/generative-ai-mastery/Materials):

| Reference material | Topic | Where it lives here |
|--------------------|-------|---------------------|
| `OpenAI/` demos (chat completions, function calling, Whisper translation, DALL·E) | API parameters, tool calling, audio, image generation | [01-Foundations/OPENAI-API-PARAMETERS-AND-MULTIMODAL.md](01-Foundations/OPENAI-API-PARAMETERS-AND-MULTIMODAL.md) |
| `LangChain_Complete_Notebook`, `LangChain_with_Hugging_Face` | Prompts, chains, sequential chains, agents, memory types | [02-LangChain-Basics/LANGCHAIN-BUILDING-BLOCKS-AND-MEMORY.md](02-LangChain-Basics/LANGCHAIN-BUILDING-BLOCKS-AND-MEMORY.md) |
| Chroma / Pinecone / Weaviate demos, website chatbot, `RAG-Demo`, `RAG-gemini`, LlamaIndex notebooks, financial stock analysis | Vector stores, RAG chains, LlamaIndex, Streamlit apps | [03-RAG-Systems/VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md](03-RAG-Systems/VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md) |
| `Multi_dataframe_Agents` | Pandas DataFrame agents | [04-Agents-and-LangGraph/DATAFRAME-AGENTS.md](04-Agents-and-LangGraph/DATAFRAME-AGENTS.md) |
| `Interview Question Creator`, `LLM-Apps-with-Chainlit-main`, Telegram chatbot | End-to-end app projects and UI options | [05-Advanced-Projects/GENAI-APP-PROJECTS.md](05-Advanced-Projects/GENAI-APP-PROJECTS.md) |
| Falcon / Llama 2 / llama.cpp notebooks, `Mistral_with_llamaindex` | Running open and quantized models locally | [06-Fine-tuning-HuggingFace/OPEN-MODELS-LOCAL-AND-QUANTIZED.md](06-Fine-tuning-HuggingFace/OPEN-MODELS-LOCAL-AND-QUANTIZED.md) |
| `Llama2 fine-tuning/`, `OpenAI/Fine_tuned_classification` | QLoRA fine-tuning, fine-tuned classification | [06-Fine-tuning-HuggingFace/FINE-TUNING-QLORA-AND-CLASSIFICATION.md](06-Fine-tuning-HuggingFace/FINE-TUNING-QLORA-AND-CLASSIFICATION.md) |
| All of the above | Interview & practice questions (sections 9–12) | [IMPORTANT-QUESTIONS.md](IMPORTANT-QUESTIONS.md) |
| Second pass over all materials | Vector DB operations, LlamaIndex internals, fine-tuning details, app engineering | [03-RAG-Systems/VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md](03-RAG-Systems/VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md) · deep-dive sections in [FINE-TUNING-QLORA-AND-CLASSIFICATION.md](06-Fine-tuning-HuggingFace/FINE-TUNING-QLORA-AND-CLASSIFICATION.md) and [GENAI-APP-PROJECTS.md](05-Advanced-Projects/GENAI-APP-PROJECTS.md) |
| Second pass over all materials | Decision matrices + debugging scenarios (sections 13–14) | [CHEATSHEET-AND-DECISION-MATRICES.md](CHEATSHEET-AND-DECISION-MATRICES.md) · [IMPORTANT-QUESTIONS.md](IMPORTANT-QUESTIONS.md#13-spot-the-bug--production-debugging-scenarios) |
| Third pass: financial stock analysis, `RAG-gemini`, Flask audio/DALL·E, Interview Question Creator, Telegram bot, HF + LangChain notebooks | File metadata & boilerplate, provider swap, upload handling, refine prompts, bot lifecycle, hosted vs local pipelines | [05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md](05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md) |
| Best reference projects | Starter templates, architecture diagrams, mock interviews | [starter-templates/](starter-templates/README.md) · [ARCHITECTURE-DIAGRAMS.md](ARCHITECTURE-DIAGRAMS.md) · [MOCK-INTERVIEWS-AND-RUBRICS.md](MOCK-INTERVIEWS-AND-RUBRICS.md) |

---

## Related Deep Notes & External Resources

- **[makan_m/learning-concepts](https://github.com/yash9614/makan_m/tree/main/learning-concepts)**
- **[agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path)** — especially:
  - `reference/TELUSKO-SESSION-MAP.md`
  - `reference/EXTERNAL-SCANNED-RESOURCES.md`
  - `reference/EXTERNAL-RAG-RESOURCES.md`
  - `reference/EXTERNAL-LANGGRAPH-TUTORIALS.md`
  - `reference/SUNNYSAVITA-FULLSTACK-GENAI-BOOTCAMP.md` (class-to-stage mapping for the Full-Stack Bootcamp)
- Strong external RAG: [sunnysavita10/Generative-AI-Indepth-Basic-to-Advance](https://github.com/sunnysavita10/Generative-AI-Indepth-Basic-to-Advance)
- Full-Stack Bootcamp: [sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0)
- Agentic course structure: [entbappy/Complete-Agentic-AI-Course](https://github.com/entbappy/Complete-Agentic-AI-Course)
- Broad GenAI guide: [aishwaryanr/awesome-generative-ai-guide](https://github.com/aishwaryanr/awesome-generative-ai-guide)
- **[UNIFIED-LEARNING-MAP.md](UNIFIED-LEARNING-MAP.md)** — cross-repo compass with direct links

---

## Original Source

Materials curated and rearranged from the course dump at [zaap_corse](https://github.com/yash9614/zaap_corse).  
API keys have been removed and replaced with placeholders.

Happy learning! Start with `01-Foundations/README.md`.

## LangChain Cross-Repo Materials (Sourangshu Pal + Telusko + Agentic Learning Path)

Sources: [sourangshupal/genai-langchain-tutorials](https://github.com/sourangshupal/genai-langchain-tutorials) (Sourangshu Pal, Krish Naik Academy), [telusko-aliens/agentic-ai-engineering-with-python](https://github.com/telusko-aliens/agentic-ai-engineering-with-python) (Telusko), and [yash9614/agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path).

| Guide | Topic |
|-------|-------|
| [02-LangChain-Basics/LANGCHAIN-1-RUNNABLES-LOADERS-AND-SPLITTERS.md](02-LangChain-Basics/LANGCHAIN-1-RUNNABLES-LOADERS-AND-SPLITTERS.md) | LangChain 1.0 package layout, raw HTTP vs SDK vs chat models, messages and token usage, Documents & metadata, Runnables (`RunnableLambda`, `RunnablePassthrough`, `RunnableParallel`), parsers, streaming & multimodal, loaders, splitters, Pydantic validation |
| [03-RAG-Systems/LANGCHAIN-RETRIEVAL-PATTERNS.md](03-RAG-Systems/LANGCHAIN-RETRIEVAL-PATTERNS.md) | FAISS deserialization safety, arXiv/Wikipedia/Tavily retrievers, multi-source RAG, fusion (score-based vs RRF), LLM vs cross-encoder reranking, query transformations, local Ollama RAG, RAGAS |
| [04-Agents-and-LangGraph/LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md](04-Agents-and-LangGraph/LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md) | `@tool`, `bind_tools`, manual loop, `create_agent`, `thread_id` memory, streaming, structured output, middleware (HITL, summarization, retry, PII, dynamic routing), Deep Agents, CrewAI vs LangGraph |
| [IMPORTANT-QUESTIONS.md §16](IMPORTANT-QUESTIONS.md#16-langchain-10-runnables-retrieval--agents-cross-repo) | 36 answered LangChain questions (L1–L36) |
| [IMPORTANT-QUESTIONS.md §17](IMPORTANT-QUESTIONS.md#17-langchain-spot-the-bug-scenarios-cross-repo) | 14 LangChain Spot-the-Bug scenarios (S25–S38) |

## RAG Bootcamp Materials (Ultimate RAG Bootcamp Course Dump)

Source: [yash9614/Ultimate-gar-Bootcamp-Using-angchain-angGraph-Lngsmith](https://github.com/yash9614/Ultimate-gar-Bootcamp-Using-angchain-angGraph-Lngsmith) (RAG bootcamp course dump).

| Guide | Topic |
|-------|-------|
| [03-RAG-Systems/RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md](03-RAG-Systems/RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md) | Ingestion & parsing (text, PDF, Word, CSV/Excel, JSON, SQL), semantic chunking, retrieval recap, CLIP multimodal RAG, PageIndex vectorless RAG, CAG & semantic caching, Neo4j graph Q&A |
| [04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md](04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md) | RAG as a LangGraph graph, agentic RAG, Corrective RAG, Adaptive RAG, self-reflection, iterative retrieval, CoT/query planning, multi-source answer synthesis, persistent memory, multi-agent RAG, guardrails, LLM gateway, LangSmith tracing & evaluation |
| [IMPORTANT-QUESTIONS.md §18](IMPORTANT-QUESTIONS.md#18-rag-bootcamp-important-rag-concepts-langgraph-rag--langsmith-answered) | 29 answered RAG bootcamp questions (R1–R29) |
| [IMPORTANT-QUESTIONS.md §19](IMPORTANT-QUESTIONS.md#19-rag-bootcamp-spot-the-bug-scenarios) | 14 RAG Spot-the-Bug scenarios (S39–S52) |

---

## Target-role additions (priority)

- **[INTERVIEW-ADDITIONS-TARGET-ROLES.md](INTERVIEW-ADDITIONS-TARGET-ROLES.md)** — LangGraph depth, MCP/A2A, project story, LLM fundamentals, eval, security, production. Includes a top-40 start list. Prefer this over the full bank for revision.
- **[DIAGRAMS-TARGET-ROLES.md](DIAGRAMS-TARGET-ROLES.md)** — Transformer, hybrid→rerank, LangGraph, interrupt/resume, supervisor, MCP, FastAPI+Docker+pgvector, guardrails, eval loop.

Priority stack for practice: **LangGraph, RAG, FastAPI, eval** — ahead of CrewAI / Chat-with-SQL / fine-tuning.

---

## Latest GenAI Trends & Up-to-Date Concepts (December 2026)

Modern concepts that were missing or dated in the path, written open-weight first (Groq, Hugging Face, Ollama, vLLM, SGLang):

| Guide | Topic |
|-------|-------|
| [01-Foundations/REASONING-MODELS-AND-MODERN-ARCHITECTURES.md](01-Foundations/REASONING-MODELS-AND-MODERN-ARCHITECTURES.md) | Reasoning models & test-time compute, RLVR, GRPO, reasoning distillation, sparse MoE, GQA/MLA KV cache, hybrid linear-attention/SSM models, RoPE/YaRN & sparse attention, FP8/FP4/INT4 quantization, Diffusion Transformers & rectified flow, native multimodal/omni models, December 2026 open-weight landscape |
| [05-Advanced-Projects/MODERN-INFERENCE-AND-SERVING.md](05-Advanced-Projects/MODERN-INFERENCE-AND-SERVING.md) | vLLM (PagedAttention, continuous batching), SGLang (RadixAttention), KV-cache sizing & quantization, prefix/prompt caching cost math, prefill/decode disaggregation, speculative decoding (EAGLE, MTP, n-gram), structured & grammar-constrained outputs, serving metrics |
| [02-LangChain-Basics/CONTEXT-ENGINEERING-AND-MODERN-POST-TRAINING.md](02-LangChain-Basics/CONTEXT-ENGINEERING-AND-MODERN-POST-TRAINING.md) | Context engineering vs prompt engineering (write/select/compress/isolate), MCP & A2A overview, post-training (SFT, DPO, RLVR/GRPO), LoRA/QLoRA/DoRA, verifiable evaluation & LLM-as-a-judge, guardrails & prompt-injection defenses |
| [IMPORTANT-QUESTIONS.md §20](IMPORTANT-QUESTIONS.md#20-latest-genai-trends-december-2026-reasoning-architectures-inference-context--post-training) | 35 answered questions (T1–T35) and 9 Spot-the-Bug scenarios (S53–S61) |
| [CHEATSHEET-AND-DECISION-MATRICES.md §13](CHEATSHEET-AND-DECISION-MATRICES.md#13-latest-genai-trends-decision-matrices-december-2026) | Reasoning vs instruct, quantization format, serving engine, post-training method, evaluation method |
| [starter-templates/07_verify_modern_genai_concepts.py](starter-templates/07_verify_modern_genai_concepts.py) | Offline stdlib checks of KV-cache/MLA sizing, GRPO advantages, speculative decoding, prompt-cache cost, MoE ratios, best-of-N, LoRA parameter count |

---

## Review Fixes: LangChain 1.x, LangGraph Depth, MCP, Evaluation, pgvector, Crews & Deployment

Fixes and additions based on an external review of this repo. All changes are additive except in-place fixes of broken imports and the README stage table / env var name.

| Review item | Where |
|-------------|-------|
| Broken `langchain.chains` imports rewritten with LCEL; legacy path via `langchain-classic` | [Starter 01](starter-templates/01_rag_chroma_citations.py) · [Starter 02](starter-templates/02_fastapi_pdf_qa_csv.py) · [Vector Stores, LlamaIndex & RAG Apps §4](03-RAG-Systems/VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md#4-modern-rag-chain-lcel) |
| Import smoke test (no API keys) | [starter-templates/smoke_test_imports.py](starter-templates/smoke_test_imports.py) |
| LangGraph: parallel + reducer, interrupts/HITL, subgraphs, `Command`/`Send`, SQLite/Postgres checkpointers, streaming | [LangGraph Workflows §4–10](04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md#4-parallel-fan-out-and-reducers) |
| MCP guide with runnable server + client, A2A section | [MCP & A2A](04-Agents-and-LangGraph/MCP-AND-A2A.md) · [server](starter-templates/mcp_learning_server.py) · [client](starter-templates/mcp_learning_client.py) |
| LangSmith + RAGAS evaluation; `LANGSMITH_*` env names | [LangSmith & RAGAS Evaluation](03-RAG-Systems/LANGSMITH-AND-RAGAS-EVALUATION.md) |
| pgvector guide and one ordered RAG path | [pgvector Guide](03-RAG-Systems/PGVECTOR-GUIDE.md) · [RAG Learning Path](03-RAG-Systems/RAG-LEARNING-PATH.md) · [Production RAG Guide §6–11](03-RAG-Systems/PRODUCTION-RAG-GUIDE.md#6-chunking-in-production) |
| CrewAI guide | [CrewAI Multi-Agent](05-Advanced-Projects/CREWAI-MULTI-AGENT.md) |
| OpenAI Agents SDK guide | [OpenAI Agents SDK](04-Agents-and-LangGraph/OPENAI-AGENTS-SDK.md) |
| FastAPI deployment with Dockerfile + compose (app + pgvector) | [FastAPI Deployment with Docker](05-Advanced-Projects/FASTAPI-DEPLOYMENT-DOCKER.md) |
| Interview questions | [IMPORTANT-QUESTIONS.md §21](IMPORTANT-QUESTIONS.md#21-review-fixes-langchain-1x-lcel-langgraph-depth-mcp-evaluation-pgvector-crews-and-deployment) |

---

## Appendix / Advanced and Specialist Topics

These topics are useful but **lower priority for app-layer GenAI / RAG / agent roles**. They stay in place (no files moved) and are grouped here for orientation. See also [APPENDIX-MODEL-INTERNALS.md](APPENDIX-MODEL-INTERNALS.md).

| Topic | Where | Why appendix |
|-------|-------|--------------|
| Reasoning models, MoE, MLA, quantization formats, diffusion | [01-Foundations/REASONING-MODELS-AND-MODERN-ARCHITECTURES.md](01-Foundations/REASONING-MODELS-AND-MODERN-ARCHITECTURES.md) | Model internals; high-level knowledge is enough for app roles |
| Inference serving (vLLM, SGLang, speculative decoding) | [05-Advanced-Projects/MODERN-INFERENCE-AND-SERVING.md](05-Advanced-Projects/MODERN-INFERENCE-AND-SERVING.md) | Inference-engineering focus |
| Voice agents, local Ollama serving | [05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md](05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md) | Specialist app type |
| Telegram bot, Chainlit UI | [05-Advanced-Projects/GENAI-APP-PROJECTS.md](05-Advanced-Projects/GENAI-APP-PROJECTS.md) · [starters 03–04](starter-templates/README.md) | UI choices, not core |
| DataFrame agents | [04-Agents-and-LangGraph/DATAFRAME-AGENTS.md](04-Agents-and-LangGraph/DATAFRAME-AGENTS.md) | Niche |
| Fine-tuning, Hugging Face pipelines | [06-Fine-tuning-HuggingFace](06-Fine-tuning-HuggingFace/README.md) | Good to know; RAG/agents/eval come first |

### Next to learn (not yet covered)

- **Langfuse** — open-source LLM observability and evaluation (tracing, scores, datasets); a self-hostable alternative/complement to LangSmith.
- **DSPy** — framework that *programs* LM pipelines as modules and optimizes prompts/weights automatically instead of hand-tuning prompt text.
- **AutoGen** — Microsoft's multi-agent conversation framework; compare its agent-chat patterns with LangGraph and CrewAI.
- **Kubernetes** — orchestrates containers for production deployment and scaling of APIs, workers and vector databases beyond docker-compose.
- **Amazon Bedrock / AgentCore** — AWS managed foundation-model access and agent runtime/deployment services for cloud production.


> **Go deeper:** [`agentic-ai-learning-path`](https://github.com/yash9614/agentic-ai-learning-path) is the single home for MCP, A2A and LangSmith depth. The links below point to files on its `main` branch, which exist once the sessions 33–34 pull request there is merged.
> - Course MCP project (tools, prompts, resources, templates, subscriptions; HTTP and stdio): [examples/course-mcp-project](https://github.com/yash9614/agentic-ai-learning-path/blob/main/examples/course-mcp-project/README.md)
> - Course A2A project and A2A auth project (401 vs `REJECTED`, action-level scopes): [examples/course-a2a-project](https://github.com/yash9614/agentic-ai-learning-path/blob/main/examples/course-a2a-project/README.md) · [examples/course-a2a-auth-project](https://github.com/yash9614/agentic-ai-learning-path/blob/main/examples/course-a2a-auth-project/README.md)
> - LangSmith RAG tracing and evaluation demo (synthetic dataset, `client.evaluate`, P50/P99): [examples/langsmith-rag-eval](https://github.com/yash9614/agentic-ai-learning-path/blob/main/examples/langsmith-rag-eval/README.md)
> - Guides: [MCP prompts, resources, subscriptions and gaps](https://github.com/yash9614/agentic-ai-learning-path/blob/main/07-mcp-integration/MCP-RESOURCES-SUBSCRIPTIONS-AND-A2A-SECURITY.md) · [A2A and MCP interoperability](https://github.com/yash9614/agentic-ai-learning-path/blob/main/07-mcp-integration/A2A-AND-MCP-INTEROPERABILITY.md) · [LangSmith guide](https://github.com/yash9614/agentic-ai-learning-path/blob/main/06-workflows-and-routing/LLM-OBSERVABILITY-TRACING-AND-MONITORING.md)
