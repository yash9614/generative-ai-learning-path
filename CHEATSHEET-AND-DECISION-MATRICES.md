# 🧭 GenAI Cheat Sheet & Decision Matrices

A quick-reference for choosing approaches and avoiding common production pitfalls. Grounded in the materials of this repo and its references (`full-stack-ai-with-python`, `generative-ai-mastery/Materials`). Use it for revision before interviews or when designing an app.

| Section | Jump |
|---|---|
| 1 | [Prompting vs RAG vs Fine-Tuning](#1-prompting-vs-rag-vs-fine-tuning) |
| 2 | [Vector Store Selection](#2-vector-store-selection) |
| 3 | [Chunking & Retrieval Quick Reference](#3-chunking--retrieval-quick-reference) |
| 4 | [Memory Strategy Selection](#4-memory-strategy-selection) |
| 5 | [Model Serving & Quantization](#5-model-serving--quantization) |
| 6 | [Agent & Tool Patterns](#6-agent--tool-patterns) |
| 7 | [Sync vs Async vs Queue vs Streaming](#7-sync-vs-async-vs-queue-vs-streaming) |
| 8 | [UI Framework Choice](#8-ui-framework-choice) |
| 9 | [Generation Parameters](#9-generation-parameters) |
| 10 | [Production GenAI Pitfalls Checklist](#10-production-genai-pitfalls-checklist) |
| 13 | [Latest GenAI Trends Decision Matrices (December 2026)](#13-latest-genai-trends-decision-matrices-december-2026) |

---

## 1. Prompting vs RAG vs Fine-Tuning

| Question | Prompt engineering | RAG | Fine-tuning (LoRA/QLoRA or hosted) |
|---|---|---|---|
| Goal | Steer behaviour quickly | Answer from external/private/changing knowledge | Consistent style, format, or task behaviour |
| Knowledge freshness | Limited to model training + prompt | Update the index anytime | Requires retraining to update |
| Citations | No | Yes (source metadata) | No |
| Upfront effort | Low | Medium (ingestion pipeline) | High (data prep, training, eval) |
| Per-request cost | Low–medium | Medium (retrieval + longer prompts) | Low per request after training; training cost upfront |
| Main risks | Inconsistent outputs | Poor retrieval, stale index | Overfitting, catastrophic forgetting, stale knowledge |
| Start here? | **Yes** | When answers need your data | Only after prompting/RAG fall short |

**Decision flow**
```
Can a good prompt (with examples/structured output) solve it? ── yes ─► Prompting
        │ no
Needs external / private / frequently changing facts or citations? ── yes ─► RAG
        │ no
Needs consistent format/style/behaviour at scale? ── yes ─► Fine-tuning (combine with RAG if needed)
```

---

## 2. Vector Store Selection

| Store | Hosting | Persistence | Metadata filtering | Scale / ops | Best for |
|---|---|---|---|---|---|
| **FAISS** | Library in your process | `save_local` / `load_local` | Limited | You manage everything | Prototypes, small/medium local corpora |
| **Chroma** | Embedded or local server | `persist_directory` (files incl. `chroma.sqlite3`) | Yes | Low ops | Local apps, demos, small production |
| **Qdrant** | Docker / cloud | Yes | Strong filtering | Moderate ops | Production RAG with filters (used in `full-stack-ai-with-python/rag`) |
| **Pinecone** | Managed cloud | Managed | Yes + namespaces | No infra to run; cost | Managed production, multi-tenant namespaces |
| **Weaviate** | Self-hosted / cloud | Yes | Yes; schema classes; hybrid search | Moderate ops | Hybrid search, schema-driven data |

**Rules**
- Index dimension must match the embedding model output (e.g. 1536 for `text-embedding-ada-002`).
- Use the same embedding model for indexing and querying.
- Separate offline indexing from online querying.

---

## 3. Chunking & Retrieval Quick Reference

| Setting in references | Value |
|---|---|
| Chroma demo | `chunk_size=1000`, `chunk_overlap=200` |
| Pinecone demo | `chunk_size=500`, `chunk_overlap=20` |
| Weaviate demo | `chunk_size=1000`, `chunk_overlap=20` |
| Website chatbot | `CharacterTextSplitter(separator='\n')`, `1000` / `200` |
| Qdrant RAG (`full-stack-ai-with-python`) | `1000` / `400` |
| Falcon multi-doc | `500` / `100` |
| Interview Question Creator | token splitter: `10000`/`200` (questions), `1000`/`100` (answers) |

| Retrieval option | When |
|---|---|
| `similarity`, `k=3–6` | Default starting point |
| `mmr` | Many near-duplicate chunks |
| `similarity_score_threshold` | Avoid returning irrelevant chunks when nothing matches |
| Metadata filters | Tenant isolation, doc type, date |
| Hybrid (dense + BM25) + reranker | Production quality retrieval |

---

## 4. Memory Strategy Selection

| Strategy | Scope | Keeps | Pros | Cons | Seen in |
|---|---|---|---|---|---|
| Message list in app | Session | All turns you append | Simple | Grows unbounded; must isolate per user | Chainlit, Telegram, voice agent |
| Buffer memory | Session | Entire conversation | Full context | Cost, context overflow | `ConversationBufferMemory` |
| Window memory / trimming | Session | Last *k* turns / token budget | Bounded | Forgets old facts | `ConversationBufferWindowMemory(k=3)` |
| Summary memory | Session | Summary + recent turns | Long chats with bounded size | Summary can lose details; extra LLM calls | — |
| LangGraph checkpointer | Thread (`thread_id`) | Graph state across restarts | Persistence, HITL, recovery | Per-thread only | MongoDB checkpointer |
| Long-term memory (mem0 / store) | User across sessions | Extracted facts | Personalization, efficient recall | Extra infra, privacy | mem0 + Qdrant (+ Neo4j) |

**Rule:** isolate memory by `session_id` / `thread_id` / `user_id` / `chat_id`. Never use a module-level global list for multi-user apps.

---

## 5. Model Serving & Quantization

| Option | Where it runs | Setup | Pros | Cons |
|---|---|---|---|---|
| Hosted API (OpenAI, Gemini, HF Inference) | Provider | API key | Best quality models, no infra | Cost per token, data leaves your infra, rate limits |
| Ollama (+ FastAPI) | Local server | `ollama pull`, REST on 11434 | Easy local serving, OpenAI-compatible endpoint | Smaller models, local hardware |
| HF `transformers` pipeline | Local / GPU | Download weights | Full control, any Hub model | VRAM/RAM needs, setup |
| `llama.cpp` + GGUF | CPU / consumer GPU | Quantized model file | Efficient on modest hardware | Some quality loss |
| LoRA / QLoRA fine-tune | Local GPU / cloud GPU | Training stack (PEFT, TRL, bitsandbytes) | Custom behaviour on open models | Training effort, evaluation |

| Precision | Memory | Quality |
|---|---|---|
| FP16 / BF16 | Baseline | Best |
| 8-bit | ~½ | Usually close |
| 4-bit (NF4 in QLoRA, GGUF Q4) | ~¼ | Small drop; depends on model/task |

---

## 6. Agent & Tool Patterns

| Pattern | Description | Use when |
|---|---|---|
| Prompted CoT loop (START/PLAN/TOOL/OBSERVE/OUTPUT) | Model emits JSON steps; your code runs tools | Learning, custom step control |
| Native tool calling (`tools`) | Provider returns structured `tool_calls` | Production agents |
| LangGraph ReAct agent | Graph with tool node + conditional edges | Stateful agents with control |
| Router / fallback | Conditional edge chooses next node/model | Cheap model first, escalate |
| DataFrame / SQL agent | LLM writes code/SQL that executes | Natural-language analytics (sandbox it) |
| Multi-agent (CrewAI, supervisor) | Specialized agents collaborate | Complex workflows |

**Safety:** allow-list tools, validate arguments (`json.loads`, never `eval`), sandbox code execution, human approval for side effects, treat tool output as untrusted.

---

## 7. Sync vs Async vs Queue vs Streaming

| Approach | Response | Best for | Watch out |
|---|---|---|---|
| Sync endpoint | Waits for full answer | Simple apps, low traffic | Blocks workers; timeouts |
| Async endpoint | Waits, but handles concurrency | Many concurrent I/O-bound requests | Still holds connection open |
| Queue + workers (RQ + Redis/Valkey) | Returns `job_id`; client polls | Long jobs (indexing, question generation) | Broker infra; job status handling; result TTL |
| Streaming (SSE / token streaming) | Tokens as generated | Chat UX | Client complexity |

---

## 8. UI Framework Choice

| UI | Strength | Gotcha |
|---|---|---|
| Streamlit | Fast data/RAG demos | Script reruns → cache resources |
| Chainlit | Chat apps, sessions, streaming | Use `cl.user_session` for per-session state |
| FastAPI + HTML/JS | Production APIs | Handle uploads safely; background jobs |
| Flask | Simple demos | `debug=True` never in production |
| Telegram / messaging | Reach users in chat apps | Per-chat state; async handlers |

---

## 9. Generation Parameters

| Parameter | Low value | High value | Tip |
|---|---|---|---|
| `temperature` | Deterministic, focused | Creative, varied | 0 for extraction/classification |
| `top_p` | Narrow sampling | Broad sampling | Tune temperature *or* top_p |
| `top_k` | Few candidates | More candidates | Open-model generation |
| `max_tokens` | Short outputs | Long outputs | Check `finish_reason == "length"` |
| `repeat_penalty` | — | Less repetition | llama.cpp |
| `n` | 1 | Multiple candidates | Rerank/choose best |

---

## 10. Production GenAI Pitfalls Checklist

**Security**
- [ ] Keys only in environment variables / secret manager; no fallback hardcoded keys.
- [ ] Upload filenames sanitized/replaced; file type and size validated; paths confined to upload dir.
- [ ] No `eval` on model output; parse JSON safely.
- [ ] No unrestricted shell/code execution tools; sandbox DataFrame/SQL agents; read-only DB users.
- [ ] Treat retrieved documents and tool outputs as untrusted (prompt injection).
- [ ] Debug mode off in production.

**State & correctness**
- [ ] Conversation state isolated per user/session/chat.
- [ ] Same embedding model for indexing and querying; dimension matches index.
- [ ] Chunk overlap and metadata (source/page) preserved for citations.
- [ ] Empty documents/pages filtered; duplicate indexing avoided with stable IDs.
- [ ] Structured outputs validated with schemas (Pydantic).

**Reliability & scale**
- [ ] Timeouts, retries with backoff, rate limiting.
- [ ] Long jobs moved to queues; job status checked before reading results; `async def` not used for RQ jobs.
- [ ] Expensive setup cached (e.g. Streamlit `st.cache_resource`).
- [ ] Step limits for agent loops.

**Evaluation & cost**
- [ ] Retrieval metrics (Hit@K, MRR) + groundedness/answer quality checks.
- [ ] Regression set run before changing prompts/models.
- [ ] Token usage tracked; history trimmed/summarized; smaller models for easy tasks.
- [ ] Logging/tracing (e.g. LangSmith) without leaking sensitive data.

---

**See also:** [IMPORTANT-QUESTIONS.md](IMPORTANT-QUESTIONS.md) · [MUST-DO-PROJECTS.md](MUST-DO-PROJECTS.md) · [UNIFIED-LEARNING-MAP.md](UNIFIED-LEARNING-MAP.md)

## 11. LangChain Cross-Repo Quick Reference

### Runnable methods

| Method | Use |
|--------|-----|
| `invoke` | One input |
| `batch` | Many inputs |
| `stream` | Output chunks |
| `ainvoke` / `abatch` / `astream` | Async servers |

### Choosing a retriever source

| Need | Retriever | Watch out for |
|------|-----------|---------------|
| Private indexed documents | Vector store retriever (FAISS, Chroma, Qdrant, pgvector) | Stale index, filtering |
| Academic papers | `ArxivRetriever` | Latency, abstracts only |
| General knowledge | `WikipediaRetriever` | Outdated pages |
| Current events | `TavilySearchAPIRetriever` | API key, cost, untrusted content |
| Private + general | Vector + external retrievers via `RunnableParallel` | Duplicates, conflicts |

### Fusion and reranking

| Choice | Prefer when |
|--------|-------------|
| Score-based fusion (`alpha`) | Scores are well calibrated and normalized |
| RRF | Scores are on different scales; robust default |
| LLM reranker | Flexible judging, small candidate sets |
| Cross-encoder reranker | Scale, consistent scores, lower cost |

### Middleware selection

| Problem | Middleware |
|---------|------------|
| Sensitive actions | `HumanInTheLoopMiddleware` (+ checkpointer) |
| Long conversations | `SummarizationMiddleware` |
| Flaky tools or APIs | `ToolRetryMiddleware`, `ModelFallbackMiddleware` |
| Personal data | `PIIMiddleware` |
| Cost / runaway loops | `ToolCallLimitMiddleware`, `ModelCallLimitMiddleware` |
| Too many tools | `LLMToolSelectorMiddleware` or dynamic tool selection |

### Choosing an agent harness

| Need | Choice |
|------|--------|
| Most tool-using assistants | `create_agent` + middleware |
| Long, open-ended, multi-step work | `create_deep_agent` |
| Custom control flow | LangGraph directly |
| Role-based collaboration | CrewAI crews/flows |

Guides: [LangChain 1.0 Runnables](02-LangChain-Basics/LANGCHAIN-1-RUNNABLES-LOADERS-AND-SPLITTERS.md) · [Retrieval Patterns](03-RAG-Systems/LANGCHAIN-RETRIEVAL-PATTERNS.md) · [Agents & Middleware](04-Agents-and-LangGraph/LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md)

## 12. RAG Bootcamp Decision Tables

### Choosing a RAG architecture

| Situation | Pattern |
|-----------|---------|
| Simple, predictable Q&A | Two-node retrieve → generate graph or LCEL chain |
| Model should choose sources or tools | Agentic RAG with retriever tools |
| Index may lack the answer | Corrective RAG with grading + web search fallback |
| Mix of general and private questions; answer quality must be checked | Adaptive RAG (router + graders) |
| Answers often incomplete | Self-reflection or iterative retrieval with query refinement |
| Complex multi-part questions | CoT / query-planning decomposition |
| Information spread across sources | Multi-source answer synthesis |
| Follow-up questions | RAG with checkpointed memory per `thread_id` |
| Separable specialist tasks | Multi-agent RAG (network, supervisor, hierarchical) |

### Alternatives to standard vector RAG

| Approach | Best for | Watch out for |
|----------|----------|---------------|
| Vector RAG | Large, changing corpora | Similarity ≠ relevance |
| PageIndex (vectorless) | Long structured documents | LLM call per retrieval |
| CAG | Small, stable knowledge that fits in context | Context size, stale preloaded data |
| Semantic cache | Repeated or similar questions | Threshold tuning, staleness, privacy |
| Graph DB Q&A (Neo4j) | Relationship and aggregation questions | Cypher generation accuracy, schema quality |
| Multimodal RAG (CLIP) | PDFs with images, charts | 77-token CLIP text limit |

### Chunking choice

| Chunking | Use when |
|----------|----------|
| Recursive character | Good default |
| Semantic (threshold) | Topic boundaries matter; can afford sentence embeddings |
| Structure-aware (headers, code, JSON) | Documents have clear structure |

### LangSmith evaluators

| Evaluator | Needs reference answer | Detects |
|-----------|------------------------|---------|
| Correctness | Yes | Wrong answers |
| Relevance | No | Off-topic answers |
| Groundedness | No | Hallucinations vs context |
| Retrieval relevance | No | Poor retrieval |

Guides: [RAG Bootcamp Ingestion & Alternatives](03-RAG-Systems/RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md) · [LangGraph RAG & LangSmith](04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md)

---

## 13. Latest GenAI Trends Decision Matrices (December 2026)

Guides: [Reasoning Models & Modern Architectures](01-Foundations/REASONING-MODELS-AND-MODERN-ARCHITECTURES.md) · [Modern Inference & Serving](05-Advanced-Projects/MODERN-INFERENCE-AND-SERVING.md) · [Context Engineering & Modern Post-Training](02-LangChain-Basics/CONTEXT-ENGINEERING-AND-MODERN-POST-TRAINING.md) · questions: [IMPORTANT-QUESTIONS.md §20](IMPORTANT-QUESTIONS.md#20-latest-genai-trends-december-2026-reasoning-architectures-inference-context--post-training).

### Reasoning model vs standard instruct model

| Situation | Prefer |
|-----------|--------|
| Multi-step math, code debugging, planning | Reasoning model (medium/high effort) |
| Classification, extraction, formatting, simple Q&A | Instruct model or reasoning with low effort / thinking off |
| Latency-critical chat | Instruct or low-effort reasoning; stream output |
| Hard task, accuracy over latency | Reasoning + test-time scaling (best-of-N with verifier) |
| Local / free tier with limited compute | Small distilled reasoning model or small instruct model |

### Quantization format

| Situation | Prefer |
|-----------|--------|
| Datacenter GPU serving, quality-sensitive | FP8 (or BF16 if memory allows) |
| GPU serving with tight memory | INT4 AWQ / GPTQ, or FP4 (MXFP4/NVFP4) on supported hardware |
| Laptop / CPU / Ollama | GGUF (e.g. Q4_K_M, Q5_K_M) |
| Fine-tuning on a small GPU | QLoRA (bitsandbytes NF4 base + LoRA adapters) |
| Long context / large batches | Also consider FP8 KV cache |

### Serving engine

| Need | Prefer |
|------|--------|
| Quick local experiments | Ollama |
| CPU / edge, GGUF | llama.cpp |
| High-throughput multi-user GPU serving | vLLM |
| Heavy prefix reuse (agents, multi-turn), structured generation | SGLang |
| No local GPU | Groq / Hugging Face Inference Providers (open-weight models) |

### Post-training method

| Goal | Prefer |
|------|--------|
| Teach format, style, domain tasks with examples | SFT (LoRA / QLoRA / DoRA) |
| Align to preferences (chosen vs rejected) | DPO or variants |
| Improve checkable reasoning (math, code) | RLVR with GRPO |
| Bring reasoning to a small model | Distillation from a reasoning model |
| Add changing knowledge | RAG / context engineering before fine-tuning |

### Evaluation method

| Output type | Prefer |
|-------------|--------|
| Exact answers, code, structured data | Programmatic checks (match, unit tests, schema) |
| Open-ended text quality | LLM-as-a-judge with rubric, calibrated to humans |
| Comparing two systems | Pairwise judge with randomized order + human spot checks |
| RAG | Retrieval metrics (Hit@K) + groundedness/faithfulness judges |

