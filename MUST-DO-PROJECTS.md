# Must-Do Projects

Complete the six **Core** projects in order. The remaining projects, 7–40, are **Optional extensions**; choose the ones that match your goals.

Starter folders for all six core projects: [projects/README.md](projects/README.md).

- [**Core — projects 1–6**](#core--projects-16)
- [**Optional extensions — projects 7–40**](#optional-extensions--projects-740)

## Recommended next 3 (after the core six)

If you want to continue without scanning the full optional list, do these first:

1. **[8. Qdrant RAG API with a Job Queue](#8-qdrant-rag-api-with-a-job-queue)** — async indexing and serving.
2. **[32. Corrective & Adaptive RAG in LangGraph](#32-corrective--adaptive-rag-in-langgraph)** — grade → rewrite → retrieve loop.
3. **[40. Sales-Analyst Text-to-SQL Assistant](#40-sales-analyst-text-to-sql-assistant)** — safer, measured text-to-SQL that extends project 5.

These cover async serving, agentic RAG, and structured-data agents. Everything else is optional.

## Evaluation habit

Every RAG-related project, **core or optional**, needs a golden set of **10–20 question/answer items** with relevant document ids and at least **one recorded metric** (Hit@3 or faithfulness/groundedness) before it is marked done. Use the [golden-set template](projects/_shared/golden_template.jsonl) and extend it to 10–20 items, then reuse [projects/_shared/eval_utils.py](projects/_shared/eval_utils.py). The working reference is [project 3](projects/03-document-qa-rag/README.md#evaluate).

## Core — projects 1–6

Do these six projects first. Each has a self-contained starter folder.

**Flagship:** Project 3 (Document Q&A / RAG) is the most complete core project and the best reference for hybrid retrieval, citations, evaluation, and serving.

## 1. Stateful Chatbot with Memory
**Core** · [Starter folder](projects/01-stateful-chatbot-with-memory/README.md) · [Definition of Done](projects/01-stateful-chatbot-with-memory/README.md#definition-of-done) · [Results](projects/01-stateful-chatbot-with-memory/README.md#results)

**Location:** [02-LangChain-Basics/chatbots-with-memory.ipynb](02-LangChain-Basics/chatbots-with-memory.ipynb)

**What you learn:**
- Storing message history per conversation (and how the older `ChatMessageHistory` / `RunnableWithMessageHistory` APIs did it)
- Session isolation with `session_id`
- Prompt templates with `MessagesPlaceholder`
- Trimming message history to control context length

**Challenge:** Add a system prompt that makes the bot answer in a specific style and persist language preference across turns.

---

## 2. LangGraph Tool-Calling Agent
**Core** · [Starter folder](projects/02-langgraph-tool-calling-agent/README.md) · [Definition of Done](projects/02-langgraph-tool-calling-agent/README.md#definition-of-done) · [Results](projects/02-langgraph-tool-calling-agent/README.md#results)

**Location:** [04-Agents-and-LangGraph/langgraph-chatbot-with-tools.ipynb](04-Agents-and-LangGraph/langgraph-chatbot-with-tools.ipynb)

**What you learn:**
- Defining tools (Wikipedia, Arxiv)
- Binding tools to an LLM
- Building a StateGraph with nodes and conditional edges
- ReAct-style loop: chatbot → tools → chatbot
- Streaming intermediate steps

**Challenge:** Add a third tool (e.g., a simple calculator or web search) and update the routing logic.

---

## 3. Document Q&A / RAG Pipeline (Production Path)
**Core** · [Starter folder](projects/03-document-qa-rag/README.md) · [Definition of Done](projects/03-document-qa-rag/README.md#definition-of-done) · [Results](projects/03-document-qa-rag/README.md#results) · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness.

Build a full RAG system and then upgrade it:

**Basic:**
1. Load documents (PDF or web)
2. Split into chunks with overlap
3. Embed and store in a vector DB
4. Retrieve relevant chunks
5. Generate answer with the retrieved context

**Production upgrades (do these):**
- Deterministic chunk IDs + rich metadata
- Hybrid search (dense + BM25) + Reciprocal Rank Fusion
- Cross-encoder reranking
- Query rewriting
- Citations in the answer
- Small evaluation set (Hit@K + LLM-as-judge for groundedness)

See `03-RAG-Systems/PRODUCTION-RAG-GUIDE.md` for the exact patterns.

**Challenge:** Add conversation memory so follow-up questions work, and measure the improvement from hybrid + reranking.

**Measured offline baseline from the project 3 starter.** These values come from 14 synthetic questions. Groundedness is a lexical proxy; faithfulness judged by an LLM and answer relevancy have not been measured. See [project 3 results](projects/03-document-qa-rag/README.md#results) for latency and your own run.

| Metric | Baseline (vector only) | + Hybrid (RRF) | + Hybrid + reranker | Golden set size |
|--------|-----------------------|----------------|---------------------|-----------------|
| Hit@3 | 1.000 | 0.929 | 0.929 | 14 |
| MRR@3 | 0.893 | 0.821 | 0.821 | 14 |
| Groundedness (lexical proxy) | 0.929 | 0.929 | 0.929 | 14 |
| Faithfulness (RAGAS / LLM-as-judge) | _to be measured_ | _to be measured_ | _to be measured_ | 14 |
| Answer relevancy | _to be measured_ | _to be measured_ | _to be measured_ | 14 |

Record your own later experiments separately, and only quote measured results in interviews.

---

## 4. LangGraph + Vector Store Routing
**Core** · [Starter folder](projects/04-vector-store-routing/README.md) · [Definition of Done](projects/04-vector-store-routing/README.md#definition-of-done) · [Results](projects/04-vector-store-routing/README.md#results) · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness.

Route queries:
- If the question is about your documents → retrieve from vector store
- Otherwise → use external search (Wikipedia)

**What you learn:** Conditional routing in LangGraph + RAG integration.

---

## 5. Chat with SQL
**Core** · [Starter folder](projects/05-chat-with-sql/README.md) · [Definition of Done](projects/05-chat-with-sql/README.md#definition-of-done) · [Results](projects/05-chat-with-sql/README.md#results)

Natural language → SQL query → answer over a SQLite database.

**What you learn:** Tool use for structured data, safety considerations around SQL generation.

---

## 6. CrewAI Multi-Agent
**Core** · [Starter folder](projects/06-crewai-researcher-writer/README.md) · [Definition of Done](projects/06-crewai-researcher-writer/README.md#definition-of-done) · [Results](projects/06-crewai-researcher-writer/README.md#results)

Define multiple specialized agents, assign tasks, and let them collaborate using tools.

**What you learn:** Multi-agent orchestration patterns.

---

## Optional extensions — projects 7–40

These projects are optional. Pick individual extensions after the core projects, or when a course or interview needs them.

## Full-Stack AI Practice Projects (from the reference repo)

These hands-on builds come from [full-stack-ai-with-python](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/full-stack-ai-with-python). Explore them as optional extensions to the core list.

### 7. CoT Tool-Calling Agent from Scratch (Weather Agent)
**Optional extension**

**Guide:** [04-Agents-and-LangGraph/COT-TOOL-AGENT.md](04-Agents-and-LangGraph/COT-TOOL-AGENT.md)

**What you learn:** START → PLAN → TOOL → OBSERVE → OUTPUT loop, structured output with Pydantic, tool registry, feeding observations back to the model, safe tool design.

**Challenge:** Add a second safe tool and a max-step guard; then rebuild it with native tool calling or LangGraph.

---

### 8. Qdrant RAG API with a Job Queue
**Optional extension** · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness. · [Safe by default](03-RAG-Systems/QDRANT-RAG-AND-ASYNC-QUEUE.md#safe-by-default)

**Guide:** [03-RAG-Systems/QDRANT-RAG-AND-ASYNC-QUEUE.md](03-RAG-Systems/QDRANT-RAG-AND-ASYNC-QUEUE.md)

**What you learn:** Separate indexing and querying, page-citation prompts, FastAPI endpoints, background jobs with RQ + Redis/Valkey, polling job status.

**Challenge:** Return job status (`queued`/`started`/`finished`/`failed`) and handle unknown job IDs gracefully.

---

### 9. LangGraph Chatbot with MongoDB Checkpointing
**Optional extension** · [Safe by default](04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md#safe-by-default)

**Guide:** [04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md](04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md)

**What you learn:** State + `add_messages` reducer, conditional routing/fallback, persistent threads with `thread_id`.

**Challenge:** Add an evaluator that routes weak answers from a small model to a stronger one.

---

### 10. Long-Term Memory Agent (mem0)
**Optional extension** · [Safe by default](04-Agents-and-LangGraph/MEMORY-AGENT-MEM0.md#safe-by-default)

**Guide:** [04-Agents-and-LangGraph/MEMORY-AGENT-MEM0.md](04-Agents-and-LangGraph/MEMORY-AGENT-MEM0.md)

**What you learn:** Retrieve relevant user memories → inject into system prompt → answer → store new memories, per-user isolation.

**Challenge:** Add a "forget me" command that deletes a user's memories.

---

### 11. Voice Agent (STT → LLM → TTS)
**Optional extension** · [Safe by default](05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md#safe-by-default)

**Guide:** [05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md](05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md)

**What you learn:** Microphone capture, speech-to-text, conversational history, text-to-speech playback, voice-friendly prompts, adding tools to a voice agent.

**Challenge:** Let the voice agent answer live weather questions and speak the result.

---

### 12. Local LLM API with Ollama + FastAPI
**Optional extension** · [Safe by default](05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md#safe-by-default)

**Guide:** [05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md](05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md)

**What you learn:** Running an open model locally, wrapping it in a `/chat` endpoint, calling it from a client.

**Challenge:** Add streaming responses or conversation history.

---

## Generative AI Mastery Practice Projects (from the second reference)

These builds come from [generative-ai-mastery/Materials](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/generative-ai-mastery/Materials).

### 13. Custom Chatbot for Any Website
**Optional extension** · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness. · [Safe by default](03-RAG-Systems/VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md#safe-by-default)

**Guide:** [03-RAG-Systems/VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md](03-RAG-Systems/VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md)

**What you learn:** Loading web pages with `UnstructuredURLLoader`, chunking, FAISS index, retrieval chains that return sources.

**Challenge:** Clean navigation/footer noise from pages and show source URLs with every answer.

---

### 14. Interview Question Creator (PDF → Q&A CSV)
**Optional extension** · [Safe by default](05-Advanced-Projects/GENAI-APP-PROJECTS.md#safe-by-default)

**Guide:** [05-Advanced-Projects/GENAI-APP-PROJECTS.md](05-Advanced-Projects/GENAI-APP-PROJECTS.md)

**What you learn:** Two chunk sizes for two jobs, refine-chain question generation, RetrievalQA answering, FastAPI upload/analyze endpoints, CSV export.

**Challenge:** Return structured JSON questions instead of splitting lines, and sanitize uploaded filenames.

---

### 15. Chainlit OrderBot
**Optional extension** · [Safe by default](05-Advanced-Projects/GENAI-APP-PROJECTS.md#safe-by-default)

**Guide:** [05-Advanced-Projects/GENAI-APP-PROJECTS.md](05-Advanced-Projects/GENAI-APP-PROJECTS.md)

**What you learn:** Chat UI with Chainlit, task-oriented system prompts, conversation history.

**Challenge:** Keep history per session instead of a global list, and verify order totals in code.

---

### 16. Financial News Analysis with LlamaIndex
**Optional extension** · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness. · [Safe by default](03-RAG-Systems/VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md#safe-by-default)

**Guide:** [03-RAG-Systems/VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md](03-RAG-Systems/VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md)

**What you learn:** Offline indexing and persistence with LlamaIndex, query engines, Streamlit report generation.

**Challenge:** Add a third report type and show which articles supported the report.

---

### 17. QLoRA Fine-Tuning of an Open Chat Model
**Optional extension**

**Guide:** [06-Fine-tuning-HuggingFace/FINE-TUNING-QLORA-AND-CLASSIFICATION.md](06-Fine-tuning-HuggingFace/FINE-TUNING-QLORA-AND-CLASSIFICATION.md)

**What you learn:** 4-bit quantization, LoRA configuration, `SFTTrainer`, chat templates, merging adapters, evaluation before/after.

**Challenge:** Train with two different LoRA ranks and compare results.

---

## Iteration 2 Practice: Debugging & Design Drills

### 18. Spot-the-Bug Drill
**Optional extension**

**Guide:** [IMPORTANT-QUESTIONS.md §13](IMPORTANT-QUESTIONS.md#13-spot-the-bug--production-debugging-scenarios)

**What you learn:** Recognising real failure modes — async RQ jobs, unchecked job status, shared global chat history, unsafe upload filenames, duplicate indexing, embedding mismatches, unapplied LoRA adapters.

**Challenge:** Reproduce three scenarios locally, fix them, and write down root cause → fix.

---

### 19. Retrieval Quality Tuning
**Optional extension** · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness.

**Guide:** [03-RAG-Systems/VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md](03-RAG-Systems/VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md)

**What you learn:** Similarity scores, score thresholds, MMR, metadata filters, and inspecting LlamaIndex `source_nodes`.

**Challenge:** For 10 queries, compare plain top-k vs threshold vs MMR and record which returns fewer irrelevant chunks.

---

### 20. Architecture Decision Write-up
**Optional extension** · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness.

**Guide:** [CHEATSHEET-AND-DECISION-MATRICES.md](CHEATSHEET-AND-DECISION-MATRICES.md)

**What you learn:** Justifying choices of prompting/RAG/fine-tuning, vector store, memory strategy, serving option, and API pattern.

**Challenge:** Write a one-page design for a multi-user document assistant covering each decision and the pitfalls checklist.

---

## Iteration 3 Practice: Build from Starters & Mock Interviews

### 21. Extend a Starter Template
**Optional extension** · [Safe by default](starter-templates/README.md#safe-by-default)

**Guide:** [starter-templates/](starter-templates/README.md)

**What you learn:** Production habits baked into clean code — persistence, citations, safe uploads, per-job outputs, per-session state.

**Challenge:** Run starter 01 on your own documents and add a Streamlit UI with `@st.cache_resource`. Then add source display to starter 05's financial mode with a ticker filter.

---

### 22. Fix-the-Reference Rebuild
**Optional extension** · [Safe by default](05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md#safe-by-default)

**Guide:** [05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md](05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md)

**What you learn:** Spotting real bugs — the Whisper demo transcribing a hardcoded file, client-controlled upload names, global Telegram state, boilerplate-heavy news files.

**Challenge:** Rebuild the Flask audio translation app safely (generated names, validation, cleanup) and the financial news indexer with ticker/date metadata.

---

### 23. Timed Mock Interview
**Optional extension**

**Guide:** [MOCK-INTERVIEWS-AND-RUBRICS.md](MOCK-INTERVIEWS-AND-RUBRICS.md)

**What you learn:** Answering under time pressure and grading yourself against rubrics.

**Challenge:** Complete all three tracks aloud, score each question 0–3, and revisit guides for any score ≤ 1.

---

### Tips for Success
- Run every notebook end-to-end.
- Modify something (change the model, add a tool, change the prompt).
- Write a short note for yourself explaining the data flow.
- Use LangSmith for tracing once you have a key.
- For RAG, always measure before/after when you add hybrid search or reranking.

## LangChain Cross-Repo Practice (Sourangshu Pal + Telusko + Agentic Learning Path)

### 24. LCEL Chain & Ingestion Pipeline
**Optional extension** · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness. · [Safe by default](02-LangChain-Basics/LANGCHAIN-1-RUNNABLES-LOADERS-AND-SPLITTERS.md#safe-by-default)

**Guide:** [LANGCHAIN-1-RUNNABLES-LOADERS-AND-SPLITTERS.md](02-LangChain-Basics/LANGCHAIN-1-RUNNABLES-LOADERS-AND-SPLITTERS.md)  
**Deliverable:** A `RunnableLambda` chain run with `invoke`/`batch`; load PDF, CSV and JSON (jq) sources keeping metadata; compare splitters with and without overlap.

### 25. Multi-Source Research RAG
**Optional extension** · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness.

**Guide:** [LANGCHAIN-RETRIEVAL-PATTERNS.md](03-RAG-Systems/LANGCHAIN-RETRIEVAL-PATTERNS.md)  
**Deliverable:** LCEL RAG over Wikipedia/arXiv plus a private vector store with `RunnableParallel`, deduplicated context, citations, error handling; compare dense, BM25 and fused retrieval, then add reranking.

### 26. Local RAG with Ollama
**Optional extension** · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness. · [Safe by default](03-RAG-Systems/LANGCHAIN-RETRIEVAL-PATTERNS.md#safe-by-default)

**Guide:** [Local RAG §6](03-RAG-Systems/LANGCHAIN-RETRIEVAL-PATTERNS.md#6-local-rag-with-ollama)  
**Deliverable:** Offline PDF Q&A with Ollama embeddings, persistent Chroma, and `ChatOllama`; compare two embedding models.

### 27. Support Agent with `create_agent`
**Optional extension** · [Safe by default](04-Agents-and-LangGraph/LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md#safe-by-default)

**Guide:** [LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md](04-Agents-and-LangGraph/LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md)  
**Deliverable:** Manual tool loop with a step limit, then `create_agent` with validated tools, memory per `thread_id`, streamed steps, and structured output with `needs_human`.

### 28. Approval-Gated & Hardened Agent
**Optional extension** · [Safe by default](04-Agents-and-LangGraph/LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md#safe-by-default)

**Guide:** [HITL approval](04-Agents-and-LangGraph/LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md#human-in-the-loop-approval)  
**Deliverable:** `HumanInTheLoopMiddleware` on an action tool with approve/edit/reject on the same thread, plus summarization, tool retry and PII redaction.

### 29. Deep Research Agent
**Optional extension**

**Guide:** [Deep Agents §10](04-Agents-and-LangGraph/LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md#10-deep-agents)  
**Deliverable:** A deep agent that plans with todos, writes notes to its virtual filesystem, delegates to a subagent, and returns a structured brief; compare steps and cost with `create_agent`.

### 30. LangChain Interview & Debugging Drill
**Optional extension**

**Guide:** [IMPORTANT-QUESTIONS.md §16](IMPORTANT-QUESTIONS.md#16-langchain-10-runnables-retrieval--agents-cross-repo) and [§17](IMPORTANT-QUESTIONS.md#17-langchain-spot-the-bug-scenarios-cross-repo)  
**Deliverable:** Answer L1–L36 aloud and fix S25–S38, writing root cause → fix for each.

## RAG Bootcamp Practice

### 31. Multi-Format Ingestion Pipeline
**Optional extension** · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness. · [Safe by default](03-RAG-Systems/RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md#safe-by-default)

**Guide:** [Ingestion & parsing §1](03-RAG-Systems/RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md#1-data-ingestion-and-parsing-0-dataingestparsing)  
**Deliverable:** Load text, PDF, DOCX, CSV and images with metadata; chunk with overlap; store with deterministic IDs; measure Hit@3 on a small golden set.

### 32. Corrective & Adaptive RAG in LangGraph
**Optional extension** · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness.

**Guide:** [Corrective & adaptive RAG](03-RAG-Systems/CORRECTIVE-ADAPTIVE-AGENTIC-RAG-GRAPHS.md)  
**Deliverable:** Grade retrieved docs; rewrite the query on poor relevance; retrieve again; compare one-shot vs corrective on Hit@3 and faithfulness.

### 33. Reflective & Iterative RAG
**Optional extension** · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness.

**Guide:** [Reflective & iterative RAG](03-RAG-Systems/REFLECTIVE-ITERATIVE-RAG.md)  
**Deliverable:** Generate, critique, and regenerate answers; stop on a quality threshold or step limit; record the average number of iterations and faithfulness.

### 34. Semantic Cache + RAG
**Optional extension** · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness.

**Guide:** [Semantic cache](03-RAG-Systems/SEMANTIC-CACHE-AND-RAG.md)  
**Deliverable:** Cache similar queries; measure cache hit rate and latency reduction on repeated or near-duplicate questions.

### 35. Multimodal PDF RAG
**Optional extension** · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness.

**Guide:** [Multimodal RAG](03-RAG-Systems/MULTIMODAL-PDF-RAG.md)  
**Deliverable:** Extract text and images from PDFs; retrieve and cite both; evaluate on a small set that requires visual content.

### 36. LangSmith RAG Evaluation
**Optional extension** · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness.

**Guide:** [LangSmith evaluation](03-RAG-Systems/LANGSMITH-EVALUATION-VECTOR-STORES-AND-SEMANTIC-CHUNKING.md)  
**Deliverable:** Upload a dataset; run an experiment with custom evaluators for Hit@K and groundedness; compare two retrieval configurations.

### 37. RAG Bootcamp Interview Drill
**Optional extension**

**Guide:** [RAG interview questions](03-RAG-Systems/RAG-BOOTCAMP-INTERVIEW-DRILL.md)  
**Deliverable:** Answer the core RAG questions aloud and note any weak areas for follow-up study.

### 38. Multimodal RAG Capstone (Local Qdrant)
**Optional extension** · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness.

**Guide:** [Multimodal Qdrant](starter-templates/14_multimodal_qdrant_rag.py)  
**Deliverable:** Local Qdrant collection with text and image embeddings; hybrid retrieval; citations; offline evaluation.

### 39. Staged Fine-Tuning, Memory RAG and Evaluation
**Optional extension** · RAG evaluation required: 10–20 golden items and Hit@3 or faithfulness.

**Guide:** [Staged fine-tuning](06-Fine-tuning-HuggingFace/STAGED-FINE-TUNING-MEMORY-RAG.md)  
**Deliverable:** Compare a base model, a LoRA-tuned model, and a RAG-augmented model on the same golden set; record which wins on faithfulness and cost.

### 40. Sales-Analyst Text-to-SQL Assistant
**Optional extension** · 20–30 labelled questions + execution accuracy (extends project 5).

**Guide:** [Chat with SQL](projects/05-chat-with-sql/README.md)  
**Deliverable:** Safer text-to-SQL with validation, read-only execution, retries, and measured execution accuracy on a labelled set.
