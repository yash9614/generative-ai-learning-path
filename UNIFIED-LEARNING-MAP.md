# 🚀 Generative AI Unified Learning Map

> **Cross-resource compass** for this Generative AI Learning Path.  
> Synthesizes high-signal materials from sunnysavita10, CampusX (campusx-official + Yash-Kavaiya/CampusX-courses), Telusko, and complementary tutorials so you can jump straight to the right notebook or folder.

**Use this alongside the stage folders in this repo.** For interview prep, use the in-repo [IMPORTANT-QUESTIONS.md](IMPORTANT-QUESTIONS.md). Pair it with [MUST-DO-PROJECTS.md](MUST-DO-PROJECTS.md) and the companion [agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path).

---

## 🎯 Core Overlap — What the Best GenAI Resources Emphasize

| Priority | Concept | Why It Matters | Best Coverage (Direct Links) |
|----------|---------|----------------|------------------------------|
| ⭐⭐⭐⭐⭐ | **Foundations (Embeddings, Transformers)** | Solid base before tools | sunnysavita10 Full-Stack Bootcamp Classes 1–15 · [Generative-AI-Indepth-Basic-to-Advance](https://github.com/sunnysavita10/Generative-AI-Indepth-Basic-to-Advance) · Stage 01 |
| ⭐⭐⭐⭐⭐ | **LangChain Basics + LCEL** | Composable chains & prompts | [campusx-official/langchain-models](https://github.com/campusx-official/langchain-models) · [langchain-prompts](https://github.com/campusx-official/langchain-prompts) · Stage 02 |
| ⭐⭐⭐⭐⭐ | **RAG (Basic → Production)** | Document Q&A that works in practice | [sunnysavita10/Generative-AI-Indepth-Basic-to-Advance](https://github.com/sunnysavita10/Generative-AI-Indepth-Basic-to-Advance) · [Full-Stack Bootcamp RAG classes](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0) · Stage 03 + PRODUCTION-RAG-GUIDE |
| ⭐⭐⭐⭐ | **LangGraph Agents & Workflows** | Stateful, tool-using systems | [campusx-official/langgraph-tutorials](https://github.com/campusx-official/langgraph-tutorials) · [chatbot-in-langgraph](https://github.com/campusx-official/chatbot-in-langgraph) · Stage 04 |
| ⭐⭐⭐⭐ | **Tool Calling + Memory** | Agents that act and remember | Stage 04 notebooks · CampusX LangGraph tools/persistence |
| ⭐⭐⭐ | **Multi-Agent (CrewAI / Orchestrator)** | Specialized collaboration | Stage 05 · sunnysavita later classes |
| ⭐⭐⭐ | **Fine-tuning & Hugging Face** | Custom models | Stage 06 · sunnysavita fine-tuning classes (18–28) |
| ⭐⭐⭐ | **Evaluation** | Know if it actually works | sunnysavita Classes 58–59 (DeepEval) · RAG evaluation patterns |

---

## 📚 Resource Map

### Primary External Sources

| Resource | Style | Strengths | How to Use With This Path |
|----------|-------|-----------|---------------------------|
| [sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0) | 59-class full-stack bootcamp (Mar–Nov 2026) | Deep foundations → fine-tuning → RAG → agents → MCP → evaluation. Interview Q bank + DeepEval | Classes 1–16 → Stage 01; 29–39 → Stage 03; 40–52 → Stage 04; 53–59 → advanced |
| [sunnysavita10/Generative-AI-Indepth-Basic-to-Advance](https://github.com/sunnysavita10/Generative-AI-Indepth-Basic-to-Advance) | Practical notebooks (541★) | Hybrid search, reranking from scratch, multimodal RAG, memory, multi-doc chat | Excellent complement to Stage 03 production RAG |
| [campusx-official/langgraph-tutorials](https://github.com/campusx-official/langgraph-tutorials) | Progressive LangGraph notebooks + scripts | Practical workflows (BMI, essay, chatbot, tools, persistence, HITL, subgraphs, RAG, MCP) | Strong parallel track for Stage 04 |
| [campusx-official/chatbot-in-langgraph](https://github.com/campusx-official/chatbot-in-langgraph) | End-to-end chatbot project | Real chatbot with LangGraph features | Pair with Stage 04 tool-calling agent |
| [Yash-Kavaiya/CampusX-courses](https://github.com/Yash-Kavaiya/CampusX-courses) | Curated CampusX course collection | GenAI with LangChain, RAG, LlamaIndex, Vision GenAI, etc. | Supplemental project ideas and structured courses |
| This repo | Structured stages + must-do projects | Clear progression + production RAG guide | Work stages in order |
| [yash9614/Nrish_Karik_SataDience → generative-ai-mastery/Materials](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/generative-ai-mastery/Materials) | Notebooks + small app projects | OpenAI API demos, LangChain basics & memory, vector DB demos, LlamaIndex, RAG apps, DataFrame agents, Chainlit/Telegram apps, open LLMs, QLoRA fine-tuning | Adapted into stage notes — see the second mapping table below |
| [yash9614/Nrish_Karik_SataDience → full-stack-ai-with-python](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/full-stack-ai-with-python) | Code-first Python scripts | Tokenization, prompt patterns, Qdrant RAG, queued RAG, LangGraph + MongoDB checkpoints, mem0 memory, CoT tool agent, voice agent, Ollama + FastAPI, HF pipelines | Adapted into stage notes — see the table below |

### Related (Your Ecosystem)

- [agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path) — deeper LangGraph, HITL, MCP, multi-agent focus
- [Ultimate-RAG-Bootcamp-LangChain-LangGraph-LangSmith](https://github.com/yash9614/Ultimate-RAG-Bootcamp-LangChain-LangGraph-LangSmith) — production RAG depth
- [mcp-learning-path](https://github.com/yash9614/mcp-learning-path)

**Recommended order:** Foundations (Stage 01 + sunnysavita early) → LangChain (Stage 02 + CampusX) → RAG (Stage 03 + sunnysavita RAG) → Agents/LangGraph (Stage 04 + CampusX LangGraph) → Advanced projects & fine-tuning.

---

## 🧱 Full-Stack AI with Python → This Repo Mapping

| Reference folder | Concept | In-repo notes |
|------------------|---------|---------------|
| `01_tokenization`, `hello_world`, `image` | Tokenization, LLM API calls, multimodal input | [01-Foundations/TOKENIZATION-AND-LLM-APIS.md](01-Foundations/TOKENIZATION-AND-LLM-APIS.md) |
| `prompts` | Zero-shot, few-shot, CoT, persona, prompt styles | [02-LangChain-Basics/PROMPT-ENGINEERING-PATTERNS.md](02-LangChain-Basics/PROMPT-ENGINEERING-PATTERNS.md) |
| `rag`, `rag_queue` | Qdrant RAG with citations, queued RAG (FastAPI + RQ) | [03-RAG-Systems/QDRANT-RAG-AND-ASYNC-QUEUE.md](03-RAG-Systems/QDRANT-RAG-AND-ASYNC-QUEUE.md) |
| `langraph_learn` | LangGraph state, conditional edges, MongoDB checkpointing | [04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md](04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md) |
| `weather_agent` | CoT + tool-calling agent | [04-Agents-and-LangGraph/COT-TOOL-AGENT.md](04-Agents-and-LangGraph/COT-TOOL-AGENT.md) |
| `mem_agent` | Memory agent with mem0 | [04-Agents-and-LangGraph/MEMORY-AGENT-MEM0.md](04-Agents-and-LangGraph/MEMORY-AGENT-MEM0.md) |
| `voice_agent`, `ollama_fastapi`, `todo_app` | Voice agents, local LLM serving | [05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md](05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md) |
| `hf_basic` | Hugging Face multimodal pipeline | [06-Fine-tuning-HuggingFace/HF-PIPELINE-BASICS.md](06-Fine-tuning-HuggingFace/HF-PIPELINE-BASICS.md) |
| — | Interview & practice questions for all of the above | [IMPORTANT-QUESTIONS.md](IMPORTANT-QUESTIONS.md) |

---

## 🧱 Generative AI Mastery → This Repo Mapping

| Reference material | Concept | In-repo notes |
|--------------------|---------|---------------|
| `OpenAI/` demos | API parameters, function calling, Whisper, image generation | [01-Foundations/OPENAI-API-PARAMETERS-AND-MULTIMODAL.md](01-Foundations/OPENAI-API-PARAMETERS-AND-MULTIMODAL.md) |
| LangChain notebooks | Prompts, chains, sequential chains, memory types | [02-LangChain-Basics/LANGCHAIN-BUILDING-BLOCKS-AND-MEMORY.md](02-LangChain-Basics/LANGCHAIN-BUILDING-BLOCKS-AND-MEMORY.md) |
| Vector DB demos, website chatbot, RAG demos, LlamaIndex | Vector stores, RAG chains, LlamaIndex, Streamlit | [03-RAG-Systems/VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md](03-RAG-Systems/VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md) |
| `Multi_dataframe_Agents` | Pandas DataFrame agents | [04-Agents-and-LangGraph/DATAFRAME-AGENTS.md](04-Agents-and-LangGraph/DATAFRAME-AGENTS.md) |
| Interview Question Creator, Chainlit, Telegram bot | App projects, UI choices | [05-Advanced-Projects/GENAI-APP-PROJECTS.md](05-Advanced-Projects/GENAI-APP-PROJECTS.md) |
| Falcon, Llama 2, llama.cpp | Open & quantized models | [06-Fine-tuning-HuggingFace/OPEN-MODELS-LOCAL-AND-QUANTIZED.md](06-Fine-tuning-HuggingFace/OPEN-MODELS-LOCAL-AND-QUANTIZED.md) |
| Llama2 fine-tuning, fine-tuned classification | QLoRA, classification fine-tuning | [06-Fine-tuning-HuggingFace/FINE-TUNING-QLORA-AND-CLASSIFICATION.md](06-Fine-tuning-HuggingFace/FINE-TUNING-QLORA-AND-CLASSIFICATION.md) |
| — | Interview & practice questions | [IMPORTANT-QUESTIONS.md](IMPORTANT-QUESTIONS.md) (sections 9–12) |
| Second pass: vector DB demos, LlamaIndex notebooks | Scores/thresholds, filtering, namespaces, query vs chat engine, response modes | [03-RAG-Systems/VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md](03-RAG-Systems/VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md) |
| Second pass: fine-tuning & app projects | LoRA details, classification logprobs, safe uploads, per-session state | Deep-dive sections in [FINE-TUNING-QLORA-AND-CLASSIFICATION.md](06-Fine-tuning-HuggingFace/FINE-TUNING-QLORA-AND-CLASSIFICATION.md) and [GENAI-APP-PROJECTS.md](05-Advanced-Projects/GENAI-APP-PROJECTS.md) |
| All references | Decision matrices & production checklist | [CHEATSHEET-AND-DECISION-MATRICES.md](CHEATSHEET-AND-DECISION-MATRICES.md) |
| All references | Debugging scenarios | [IMPORTANT-QUESTIONS.md §13](IMPORTANT-QUESTIONS.md#13-spot-the-bug--production-debugging-scenarios) |
| Third pass: financial news, RAG-gemini, Flask demos, Interview Question Creator, Telegram, HF notebooks | Remaining project details & fixes | [05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md](05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md) |
| Best reference projects | Starter templates | [starter-templates/](starter-templates/README.md) |
| All references | Architecture diagrams & mock interviews | [ARCHITECTURE-DIAGRAMS.md](ARCHITECTURE-DIAGRAMS.md) · [MOCK-INTERVIEWS-AND-RUBRICS.md](MOCK-INTERVIEWS-AND-RUBRICS.md) |

---

## 🗺️ Recommended Unified Path

| Phase | Duration | Focus | Primary Resources (Direct) | This Repo Stage |
|-------|----------|-------|----------------------------|-----------------|
| **1. Foundations** | 1–2 weeks | NLP basics, embeddings, transformers intuition, [responsible AI](IMPORTANT-QUESTIONS.md#1-foundations-tokenization-llm-apis-multimodal), [Responses API](01-Foundations/OPENAI-RESPONSES-API-VS-CHAT-COMPLETIONS.md) | sunnysavita Classes 1–15 · [Generative-AI-Indepth](https://github.com/sunnysavita10/Generative-AI-Indepth-Basic-to-Advance) · Stage 01 | `01-Foundations` |
| **2. LangChain Basics** | 1 week | Chains, prompts, memory, LCEL, structured output, [Contextual retrieval & late chunking](03-RAG-Systems/CONTEXTUAL-RETRIEVAL-AND-LATE-CHUNKING.md) | [campusx langchain-models](https://github.com/campusx-official/langchain-models) · [langchain-prompts](https://github.com/campusx-official/langchain-prompts) · Stage 02 | `02-LangChain-Basics` |
| **3. RAG Systems** | 1–2 weeks | Document Q&A → production (hybrid, rerank, eval), [LLM security](04-Agents-and-LangGraph/LLM-SECURITY-OWASP-AND-BROWSER-AGENTS.md) | sunnysavita Classes 29–39 · [Generative-AI-Indepth](https://github.com/sunnysavita10/Generative-AI-Indepth-Basic-to-Advance) · Stage 03 + PRODUCTION-RAG-GUIDE | `03-RAG-Systems` |
| **4. Agents & LangGraph** | 1–2 weeks | Tool calling, stateful agents, routing, HITL, [EU AI Act](05-Advanced-Projects/EU-AI-ACT-ESSENTIALS-FOR-GENAI.md) | [campusx langgraph-tutorials](https://github.com/campusx-official/langgraph-tutorials) (esp. 9–15) · [chatbot-in-langgraph](https://github.com/campusx-official/chatbot-in-langgraph) · Stage 04 | `04-Agents-and-LangGraph` |
| **5. Advanced Projects** | 1 week | Multi-agent, SQL chat, search | Stage 05 · CampusX GenAI projects | `05-Advanced-Projects` |
| **6. Fine-tuning (Optional)** | Optional | Hugging Face, LoRA, etc. | sunnysavita Classes 18–28 · Stage 06 | `06-Fine-tuning-HuggingFace` |

---

## 🏆 Must-Do Projects (With Direct Links)

Complete in order. Full details in [MUST-DO-PROJECTS.md](MUST-DO-PROJECTS.md).

| # | Project | Skills | Direct Links to Start |
|---|---------|--------|-----------------------|
| 1 | Stateful Chatbot with Memory | Memory, session isolation, LCEL | Stage 02 [chatbots-with-memory.ipynb](02-LangChain-Basics/chatbots-with-memory.ipynb) · [campusx 9_basic_chatbot](https://github.com/campusx-official/langgraph-tutorials/blob/main/9_basic_chatbot.ipynb) |
| 2 | LangGraph Tool-Calling Agent | Tools, conditional edges, ReAct | Stage 04 [langgraph-chatbot-with-tools.ipynb](04-Agents-and-LangGraph/langgraph-chatbot-with-tools.ipynb) · [campusx 11_tools](https://github.com/campusx-official/langgraph-tutorials/blob/main/11_tools.ipynb) · [chatbot-in-langgraph](https://github.com/campusx-official/chatbot-in-langgraph) |
| 3 | Conversational / Production RAG | Hybrid search, rerank, eval, citations | Stage 03 + [PRODUCTION-RAG-GUIDE.md](03-RAG-Systems/PRODUCTION-RAG-GUIDE.md) · [sunnysavita Generative-AI-Indepth](https://github.com/sunnysavita10/Generative-AI-Indepth-Basic-to-Advance) · [campusx 13_rag](https://github.com/campusx-official/langgraph-tutorials/blob/main/13_rag.ipynb) |
| 4 | LangGraph + Vector Store Routing | Conditional routing + RAG | Stage 04 routing examples · CampusX workflows |
| 5 | Chat with SQL | Structured data tools | Stage 05 · CampusX practical projects |
| 6 | CrewAI Multi-Agent System | Multi-agent orchestration | Stage 05 · sunnysavita multi-agent classes |

---

## 🔑 Concept Cheat Sheet (With Jump Links)

| Term | One-Liner | Jump To |
|------|-----------|---------|
| **Embeddings** | Dense vector representations of text | sunnysavita early classes · Stage 01 |
| **LCEL** | LangChain Expression Language for composing runnables | Stage 02 · [campusx langchain-models](https://github.com/campusx-official/langchain-models) |
| **RAG** | Retrieve relevant chunks → augment prompt → generate | Stage 03 · [sunnysavita Generative-AI-Indepth](https://github.com/sunnysavita10/Generative-AI-Indepth-Basic-to-Advance) |
| **Hybrid Search + RRF** | Dense + sparse (BM25) merged robustly | Stage 03 PRODUCTION-RAG-GUIDE · sunnysavita practical RAG |
| **Reranking** | Cross-encoder re-scores top candidates | Stage 03 · sunnysavita |
| **StateGraph** | Explicit graph of nodes + edges over shared state | Stage 04 · [campusx langgraph-tutorials](https://github.com/campusx-official/langgraph-tutorials) |
| **Tool Calling** | LLM decides when/how to call functions | Stage 04 · [campusx 11_tools](https://github.com/campusx-official/langgraph-tutorials/blob/main/11_tools.ipynb) |
| **Checkpointer / Memory** | Persist state across turns | Stage 02/04 · [campusx 10_persistence](https://github.com/campusx-official/langgraph-tutorials/blob/main/10_persistence.ipynb) |
| **HITL** | Interrupt for human approval | [campusx 14_hitl](https://github.com/campusx-official/langgraph-tutorials/blob/main/14_hitl.ipynb) |
| **Subgraph** | Nested graph for modularity | [campusx 15_subgraphs](https://github.com/campusx-official/langgraph-tutorials/blob/main/15_subgraphs.ipynb) |
| Responses API | OpenAI-recommended API for new projects, with typed items and hosted tools | [Responses API](01-Foundations/OPENAI-RESPONSES-API-VS-CHAT-COMPLETIONS.md) |
| Contextual retrieval & late chunking | Add document context to chunks as text or through the embedding model | [Contextual retrieval & late chunking](03-RAG-Systems/CONTEXTUAL-RETRIEVAL-AND-LATE-CHUNKING.md) |
| LLM security | OWASP risks, jailbreak defenses and safe browser agents | [LLM security](04-Agents-and-LangGraph/LLM-SECURITY-OWASP-AND-BROWSER-AGENTS.md) |
| EU AI Act | Risk-based EU rules for AI systems and general-purpose models | [EU AI Act](05-Advanced-Projects/EU-AI-ACT-ESSENTIALS-FOR-GENAI.md) |

---

## 🛠️ Practical Setup

```bash
uv sync   # or uv add langchain langchain-openai langgraph chromadb python-dotenv
cp .env.example .env   # if present; otherwise create one
# Add OPENAI_API_KEY, optional GROQ / HF / LANGCHAIN keys
uv run jupyter lab
```

- Prefer `uv`.
- Never hardcode keys.
- Start with cheaper models (`gpt-6-luna` or `openai/gpt-oss-20b` on Groq).
- Enable LangSmith tracing early for agents and RAG.

---

## 📎 Quick Links

- [MUST-DO-PROJECTS.md](MUST-DO-PROJECTS.md)
- [IMPORTANT-QUESTIONS.md](IMPORTANT-QUESTIONS.md)
- [CHEATSHEET-AND-DECISION-MATRICES.md](CHEATSHEET-AND-DECISION-MATRICES.md)
- [sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0)
- [sunnysavita10/Generative-AI-Indepth-Basic-to-Advance](https://github.com/sunnysavita10/Generative-AI-Indepth-Basic-to-Advance)
- [campusx-official/langgraph-tutorials](https://github.com/campusx-official/langgraph-tutorials)
- [campusx-official/chatbot-in-langgraph](https://github.com/campusx-official/chatbot-in-langgraph)
- [campusx-official/langchain-models](https://github.com/campusx-official/langchain-models)
- [Yash-Kavaiya/CampusX-courses](https://github.com/Yash-Kavaiya/CampusX-courses)
- [agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path) (deeper agentic focus)
- [Ultimate RAG Bootcamp](https://github.com/yash9614/Ultimate-RAG-Bootcamp-LangChain-LangGraph-LangSmith)

---

**Last updated:** 21 November 2026  
**Purpose:** Cross-repo compass for the Generative AI Learning Path. Update when new high-signal notebooks appear.

Happy learning! Start with `01-Foundations/README.md` and this map. 🤖

## 🧱 LangChain Cross-Repo Materials → This Repo Mapping

Sources: [sourangshupal/genai-langchain-tutorials](https://github.com/sourangshupal/genai-langchain-tutorials) (Sourangshu Pal, Krish Naik Academy), [telusko-aliens/agentic-ai-engineering-with-python](https://github.com/telusko-aliens/agentic-ai-engineering-with-python) (Telusko), and [yash9614/agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path).

| Reference material | Goes to |
|--------------------|---------|
| sourangshupal `01_Introduction_and_Fundamentals`, `02_Document_Loaders`, `03_Text_Splitting_Strategies`; Telusko `Getting Started with LangChain` (23-08, 29-08-2026), `Data Modeling with Pydantic` | [LangChain 1.0 Runnables, Loaders & Splitters](02-LangChain-Basics/LANGCHAIN-1-RUNNABLES-LOADERS-AND-SPLITTERS.md) |
| sourangshupal `05_Vector_Stores`, `08_External_Index_Retrievers`, `02_fusion_retrieval`, `03_reranking`, `04_query_transformations`, `simple_rag_langchain`, `local_rag_ollama`, RAGAS notebooks; Telusko RAG sessions | [LangChain Retrieval Patterns](03-RAG-Systems/LANGCHAIN-RETRIEVAL-PATTERNS.md) |
| sourangshupal `06_AI_Agents_with_LangChain`; Telusko `LangChain Tools and Agents`, `Tool Calling (Part-2)`, `Agent Middleware` (06-09, 12-09-2026), CrewAI sessions | [LangChain Agents, Middleware & Deep Agents](04-Agents-and-LangGraph/LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md) |
| agentic-ai-learning-path LangChain guides (core building blocks, runnables/loaders/retrievers, tools/`create_agent`/middleware, ReAct → Deep Agents, CrewAI) | Rewritten and merged into the three guides above |
| Interview questions | [IMPORTANT-QUESTIONS.md §16](IMPORTANT-QUESTIONS.md#16-langchain-10-runnables-retrieval--agents-cross-repo) and [§17](IMPORTANT-QUESTIONS.md#17-langchain-spot-the-bug-scenarios-cross-repo) |

## 🧱 RAG Bootcamp → This Repo Mapping

Source: [yash9614/Ultimate-gar-Bootcamp-Using-angchain-angGraph-Lngsmith](https://github.com/yash9614/Ultimate-gar-Bootcamp-Using-angchain-angGraph-Lngsmith) (RAG bootcamp course dump).

| Bootcamp material | Goes to |
|-------------------|---------|
| `0-DataIngestParsing/` (text, PDF, Word, CSV/Excel, JSON, SQL), `1-semantichunking.ipynb`, vector store notebooks (in-memory, FAISS, Chroma, Pinecone, AstraDB) | [RAG Bootcamp Ingestion & Alternatives §1–3](03-RAG-Systems/RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md) |
| `1-multimodalopenai.ipynb`, `PageIndex_Vectorless_RAG_CrashCourse (1).ipynb`, `cache_augment_generation.ipynb`, `graphdb/` | [RAG Bootcamp Ingestion & Alternatives §4–7](03-RAG-Systems/RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md) |
| `1-agenticrag`, `2-CorrectiveRAG`, `4-AdaptiveRAG`, `4-Selfreflection`, `6-Iterativeretrieval`, `3-COTRag`, `5-QueryPlanningdecomposition`, `7-answersynthesis`, `ragmemory`, `8-multiagent`, `endtoendproject/` | [LangGraph RAG Architectures §1–9](04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md) |
| `langchain_guardrails_crash_course.ipynb`, `llm_gateway_tutorial.ipynb`, `1-rag_evaluation.ipynb`, `3-Debugging/` | [LangGraph RAG Architectures §10–12](04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md) |
| Dense/sparse hybrid, MMR, reranking, query expansion/decomposition, HyDE, `langchain_updated/` (models, tools, messages, structured output, middleware), LangGraph basics | Already covered in [LangChain Retrieval Patterns](03-RAG-Systems/LANGCHAIN-RETRIEVAL-PATTERNS.md), [LangChain 1.0 Runnables](02-LangChain-Basics/LANGCHAIN-1-RUNNABLES-LOADERS-AND-SPLITTERS.md), [Agents & Middleware](04-Agents-and-LangGraph/LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md) and [LangGraph Workflows](04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md) |
| Interview questions | [IMPORTANT-QUESTIONS.md §18](IMPORTANT-QUESTIONS.md#18-rag-bootcamp-important-rag-concepts-langgraph-rag--langsmith-answered) and [§19](IMPORTANT-QUESTIONS.md#19-rag-bootcamp-spot-the-bug-scenarios) |

## Full-Stack GenAI Bootcamp (Sunny Savita) → This Repo

Source: [sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0) by Sunny Savita. The repository has no license, so these are reference links only. The notes and starters in this repo are original and do not copy its notebooks, PDFs, datasets or archives.

| Bootcamp folder | Where it is used here |
|-----------------|-----------------------|
| [Assignment-02 — Transformer from scratch](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Assignment-02-Understand-the-Transformer-code-from%20scratch) | [Starter 08](starter-templates/08_tiny_transformer_from_scratch.py) · [Foundations](01-Foundations/README.md#hands-on-tiny-transformer-from-scratch) |
| [Assignment-06 — memory-augmented RAG](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Assignment-06-memory_augmented_rag_assignment) | [Starter 09](starter-templates/09_memory_augmented_rag.py) · [Memory guide](04-Agents-and-LangGraph/MEMORY-AGENT-MEM0.md#memory-augmented-rag-starter) |
| [Class 23 — preference alignment](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-23-13-Jun-2026-Preference-Alignment), [Class 24 — Unsloth](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-24-14-Jun-2026-Finetuning-with-unsloth), [Class 25 — vision fine-tuning](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-25-20-Jun-2026-Multimodel-Finetuning), [Class 28 — RLHF and DPO](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-28-28-June-2026-RLHF-DPO) | [Staged post-training](06-Fine-tuning-HuggingFace/STAGED-POST-TRAINING-CPT-SFT-DPO.md) · [Starter 10](starter-templates/10_staged_finetuning_cpt_sft_dpo.py) |
| [Class 30 — data parsing](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-30-Data-Parsing-for-RAG), [Class 32 — parsing extended](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-32-18-July-2026-Data-Parsing-Extended), [Class 35 — chunking](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-35-26-July-2026-Chuking-Retriever) | [Starter 12](starter-templates/12_pdf_parsing_for_rag.py) · [Production RAG §12](03-RAG-Systems/PRODUCTION-RAG-GUIDE.md#12-ingestion-and-parsing-before-retrieval) |
| [Class 39 — multimodal RAG, final](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-39-16-Aug-2026-MM-RAG-Project-Final), [Assignment-05 — design brief](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Assignment-05-RAG-MMRAG) | [Starter 14](starter-templates/14_multimodal_qdrant_rag.py) · [Capstone checklist](MUST-DO-PROJECTS.md#38-multimodal-rag-capstone-local-qdrant) |
| [Class 56 — guardrails](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-56-31-Oct-2026-Guradrails-and-Security-Part-1) | [Starter 13](starter-templates/13_guardrails_offline_checks.py) · [Offline guardrail checks](04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md#13-offline-guardrail-checks) |
| [Class 58 — evaluation](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-58-14-Nov-2026-Evaluation), [Class 59 — DeepEval](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-59-15-Nov-2026-Evaluation-part-2-deepeval) | [Starter 11](starter-templates/11_deepeval_rag_and_agent_eval.py) · [DeepEval §7](03-RAG-Systems/LANGSMITH-AND-RAGAS-EVALUATION.md#7-deepeval-for-rag-and-agent-evaluation) |
| Overlap, link only: [Class 36 — retrievers](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-36-29-July-5-Aug-2026-Retriever), [Class 37 — advanced retrievers](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-37-08-Aug-2026-prompting-advance-retriever), [Class 42 — Groq tool calling](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-42-29-and-30-Aug-2026-tool-calling-methods-and-agent-with-tool-calling) | Already covered by the retrieval and agent notes in stages 03 and 04 |
