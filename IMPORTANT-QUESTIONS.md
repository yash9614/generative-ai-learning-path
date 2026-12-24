
---

**Target-role additions (start here for revision):** [INTERVIEW-ADDITIONS-TARGET-ROLES.md](INTERVIEW-ADDITIONS-TARGET-ROLES.md)

# ❓ Important Interview & Practice Questions

A master question bank for this learning path, organised by stage. Sections 1–8 cover the core path and `full-stack-ai-with-python`; sections 9–12 add topics from `generative-ai-mastery/Materials`; sections 13–14 add debugging scenarios and deep-dive follow-ups; sections 16–17 add cross-repo LangChain questions and debugging scenarios. For timed practice, use the [Mock Interviews & Grading Rubrics](MOCK-INTERVIEWS-AND-RUBRICS.md); for code to practise on, see the [Starter Templates](starter-templates/README.md). Each answer is written to be said out loud in an interview: a crisp core answer, then trade-offs and practical gotchas.

**How to use:** after finishing each stage, answer the questions without looking, then compare. Questions marked 🧪 are hands-on practice tasks.

| Section | Stage material |
|---------|----------------|
| [1. Foundations](#1-foundations-tokenization-llm-apis-multimodal) | [01-Foundations](01-Foundations/README.md) · [Tokenization & LLM APIs](01-Foundations/TOKENIZATION-AND-LLM-APIS.md) |
| [2. Prompt Engineering & Structured Outputs](#2-prompt-engineering--structured-outputs) | [02-LangChain-Basics](02-LangChain-Basics/README.md) · [Prompt Patterns](02-LangChain-Basics/PROMPT-ENGINEERING-PATTERNS.md) |
| [3. RAG Systems & Queued RAG](#3-rag-systems--queued-rag) | [03-RAG-Systems](03-RAG-Systems/README.md) · [Qdrant RAG & Async Queue](03-RAG-Systems/QDRANT-RAG-AND-ASYNC-QUEUE.md) · [Production RAG Guide](03-RAG-Systems/PRODUCTION-RAG-GUIDE.md) |
| [4. Agents & LangGraph](#4-agents--langgraph) | [04-Agents-and-LangGraph](04-Agents-and-LangGraph/README.md) · [LangGraph Workflows](04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md) · [CoT Tool Agent](04-Agents-and-LangGraph/COT-TOOL-AGENT.md) |
| [5. Memory-Enabled Agents](#5-memory-enabled-agents) | [Memory Agent with mem0](04-Agents-and-LangGraph/MEMORY-AGENT-MEM0.md) |
| [6. Voice Agents & Full-Stack Serving](#6-voice-agents--full-stack-serving) | [05-Advanced-Projects](05-Advanced-Projects/README.md) · [Voice & Local LLM Serving](05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md) |
| [7. Hugging Face & Fine-Tuning](#7-hugging-face--fine-tuning) | [06-Fine-tuning-HuggingFace](06-Fine-tuning-HuggingFace/README.md) · [HF Pipeline Basics](06-Fine-tuning-HuggingFace/HF-PIPELINE-BASICS.md) |
| [8. Full-Stack AI System Design](#8-full-stack-ai-system-design-rapid-fire) | Across stages |
| [9. LangChain Building Blocks, Chains & Memory Types](#9-langchain-building-blocks-chains--memory-types) | [LangChain Building Blocks & Memory](02-LangChain-Basics/LANGCHAIN-BUILDING-BLOCKS-AND-MEMORY.md) |
| [10. Vector Stores, LlamaIndex & RAG Apps](#10-vector-stores-llamaindex--rag-apps) | [Vector Stores, LlamaIndex & RAG Apps](03-RAG-Systems/VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md) |
| [11. GenAI App Projects & Deployment Patterns](#11-genai-app-projects--deployment-patterns) | [GenAI App Projects](05-Advanced-Projects/GENAI-APP-PROJECTS.md) · [DataFrame Agents](04-Agents-and-LangGraph/DATAFRAME-AGENTS.md) |
| [12. Open Models, Quantization & Fine-Tuning](#12-open-models-quantization--fine-tuning) | [Open Models](06-Fine-tuning-HuggingFace/OPEN-MODELS-LOCAL-AND-QUANTIZED.md) · [QLoRA & Classification](06-Fine-tuning-HuggingFace/FINE-TUNING-QLORA-AND-CLASSIFICATION.md) |
| [13. Spot the Bug & Production Debugging Scenarios](#13-spot-the-bug--production-debugging-scenarios) | Reference notebooks & apps across all stages |
| [14. Deep-Dive Follow-ups (Iteration 2)](#14-deep-dive-follow-ups-iteration-2) | [Vector DB & LlamaIndex Deep Dive](03-RAG-Systems/VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md) · [Cheat Sheet](CHEATSHEET-AND-DECISION-MATRICES.md) |
| [16. LangChain 1.0, Runnables, Retrieval & Agents (Cross-Repo)](#16-langchain-10-runnables-retrieval--agents-cross-repo) | [LangChain 1.0 Runnables](02-LangChain-Basics/LANGCHAIN-1-RUNNABLES-LOADERS-AND-SPLITTERS.md) · [Retrieval Patterns](03-RAG-Systems/LANGCHAIN-RETRIEVAL-PATTERNS.md) · [Agents & Middleware](04-Agents-and-LangGraph/LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md) |
| [17. LangChain Spot the Bug Scenarios (Cross-Repo)](#17-langchain-spot-the-bug-scenarios-cross-repo) | Same guides (S25–S38) |
| [18. RAG Bootcamp: Important RAG Concepts, LangGraph RAG & LangSmith](#18-rag-bootcamp-important-rag-concepts-langgraph-rag--langsmith-answered) | [RAG Bootcamp Ingestion & Alternatives](03-RAG-Systems/RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md) · [LangGraph RAG & LangSmith](04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md) |
| [19. RAG Bootcamp Spot the Bug Scenarios](#19-rag-bootcamp-spot-the-bug-scenarios) | Same guides (S39–S52) |
| [20. Latest GenAI Trends (December 2026)](#20-latest-genai-trends-december-2026-reasoning-architectures-inference-context--post-training) | [Reasoning Models & Modern Architectures](01-Foundations/REASONING-MODELS-AND-MODERN-ARCHITECTURES.md) · [Modern Inference & Serving](05-Advanced-Projects/MODERN-INFERENCE-AND-SERVING.md) · [Context Engineering & Modern Post-Training](02-LangChain-Basics/CONTEXT-ENGINEERING-AND-MODERN-POST-TRAINING.md) |
| [21. Review Fixes](#21-review-fixes-langchain-1x-lcel-langgraph-depth-mcp-evaluation-pgvector-crews-and-deployment) | Review-fix guides (V1–V36, V-S1–V-S6) |

---

## 1. Foundations: Tokenization, LLM APIs, Multimodal

**Q1. What is a token, and why do LLMs use sub-word tokens?**  
A token is a chunk of text (often a sub-word) mapped to an integer ID in a fixed vocabulary. Sub-word tokenization (e.g. BPE-style) balances vocabulary size and coverage: common words stay whole, rare words split into pieces, and unseen words can still be represented — avoiding huge word vocabularies and excessive unknown tokens.

**Q2. Why does token count matter?**  
It drives **cost** (billing per input/output token), **context-window limits**, **latency**, and **RAG chunk sizing**. Rough English rule: 1 token ≈ 4 characters ≈ ¾ of a word; code, emoji and many non-English scripts use more tokens per character.

**Q3. How do you count tokens for an OpenAI model in Python?**  
`tiktoken`: `enc = tiktoken.encoding_for_model("gpt-4o"); len(enc.encode(text))`. `enc.decode(ids)` converts back. Hugging Face models use their own tokenizer (`AutoTokenizer.from_pretrained(...)`).

**Q4. What are the chat message roles?**  
`system` (behaviour/rules/persona), `user` (input), `assistant` (previous model outputs, used for history). Some newer OpenAI models also use `developer` for application-level instructions. The model itself is stateless — *you* resend history to create a "conversation".

**Q5. How can you call Gemini with the OpenAI SDK?**  
Use Gemini's OpenAI-compatible endpoint: `OpenAI(api_key=GEMINI_KEY, base_url="https://generativelanguage.googleapis.com/v1beta/")` and a Gemini model name. Benefit: easy provider switching. Gotcha: compatibility isn't total — some parameters/features differ.

**Q6. How do you send an image to a chat model?**  
Make `content` a list of parts: `{"type": "text", ...}` plus `{"type": "image_url", "image_url": {"url": ...}}` (URL or base64 data URL). Only vision-capable models accept images; images consume tokens too.

**Q7. Where should API keys live?**  
In environment variables / `.env` loaded with `python-dotenv`, never in source code or git. Add `.env` to `.gitignore`. If a key is committed, rotate it.

🧪 Tokenize an English, a Hindi and a code snippet; compare tokens per character.

---

## 2. Prompt Engineering & Structured Outputs

**Q1. Zero-shot vs few-shot prompting?**  
Zero-shot gives only the instruction; few-shot adds example input→output pairs. Few-shot improves format adherence, style and edge-case handling, at the cost of more tokens. Start zero-shot; add examples when outputs are inconsistent.

**Q2. What makes good few-shot examples?**  
Correct labels, consistent formatting, coverage of typical and edge cases (e.g. refusals), and no accidental bias toward one answer. The model imitates examples — a mislabelled example (as in the reference few-shot file) teaches the wrong behaviour.

**Q3. What is chain-of-thought prompting, and why does it help?**  
Encouraging the model to work through intermediate reasoning steps before the final answer. It improves multi-step reasoning (math, logic, planning). Trade-offs: more tokens/latency; the displayed reasoning is not guaranteed to reflect the true internal process.

**Q4. How can you implement CoT as a controlled step loop?**  
Ask for one JSON step per response (`START`/`PLAN`/`OUTPUT`), append each step to message history, and loop until `OUTPUT`. This yields parseable, streamable reasoning steps and extends to tools (`TOOL`/`OBSERVE`). Always add a max-iteration guard.

**Q5. What is persona prompting?**  
Describing an identity (background, tone, expertise) plus sample replies so the model answers in that style. Useful for branded assistants and simulations; watch for persona drift in long chats and be transparent with users.

**Q6. JSON mode vs Structured Outputs vs "please reply in JSON"?**  
Prompt-only is unreliable (extra prose, code fences). JSON mode (`response_format={"type": "json_object"}`) guarantees valid JSON but not your schema. Structured Outputs with a JSON schema / Pydantic model (`chat.completions.parse`, LangChain `with_structured_output`) enforces the schema where supported. Always validate in code.

**Q7. What are Alpaca, ChatML and INST prompt formats?**  
Templates that open models were trained on: Alpaca (`### Instruction:`, `### Input:`, `### Response:`), ChatML (role/content messages), INST (`[INST] ... [/INST]`, Llama 2 chat). Use the model's chat template (`apply_chat_template`) when running open models.

**Q8. Common prompt-engineering gotchas?**  
Conflicting instructions; vague output formats; examples with invalid JSON; doubled braces `{{ }}` outside format strings; putting critical rules only in the user message; trusting the model to always obey scope restrictions (enforce critical rules in code too).

🧪 Build a zero-shot and a few-shot JSON classifier and compare consistency over 10 inputs.

---

## 3. RAG Systems & Queued RAG

**Q1. Explain the RAG pipeline.**  
*Indexing:* load documents → split into chunks (with overlap) → embed → store in a vector DB with metadata. *Querying:* embed the question → retrieve top-k similar chunks → insert them into the prompt as context → LLM answers grounded in that context.

**Q2. Why separate indexing and querying?**  
Indexing is expensive and only needed when documents change. Querying must be fast per request and just connects to the existing collection (`from_existing_collection`).

**Q3. Why must the embedding model be the same for indexing and querying?**  
Similarity search compares vectors in one embedding space. Different models produce incompatible spaces (often different dimensions), so results become meaningless or the DB errors.

**Q4. How do chunk size and overlap affect RAG?**  
Small chunks → precise retrieval but less context; large chunks → more context but diluted relevance and bigger prompts. Overlap prevents answers being split across chunk boundaries, but increases storage and duplicates. Tune empirically with an evaluation set.

**Q5. How do you add citations to RAG answers?**  
Keep metadata (source file, page number from `PyPDFLoader`) on each chunk, include it in the context, and instruct the model to reference page numbers/sources in its answer.

**Q6. How do you reduce hallucinations in RAG?**  
Retrieve better context (hybrid search, reranking, query rewriting), instruct "answer only from the context; if not present, say you don't know", require citations, and evaluate groundedness (LLM-as-judge/RAGAS). See [PRODUCTION-RAG-GUIDE.md](03-RAG-Systems/PRODUCTION-RAG-GUIDE.md).

**Q7. What is Qdrant and why use a vector database?**  
Qdrant is an open-source vector database for storing embeddings and doing fast similarity search with metadata filtering. Vector DBs add indexing (ANN), persistence, filtering and scaling beyond in-memory arrays.

**Q8. Why put RAG behind a job queue (RQ + Redis/Valkey)?**  
Retrieval + LLM generation can take seconds. Enqueueing the work lets the API return a `job_id` immediately, workers process jobs in the background, and you can scale workers independently, retry failures, and absorb traffic spikes. The client polls `/job-status` or gets notified via webhook/WebSocket.

**Q9. Async endpoints vs background queues?**  
Async endpoints let one process handle many concurrent I/O waits but keep the HTTP request open until the LLM finishes. Queues decouple request and processing entirely, add durability/retries, but need a broker and a polling/notification mechanism and make token streaming harder.

**Q10. Gotchas with RQ workers?**  
Jobs must be importable by module path; `async def` jobs return coroutine objects (use plain `def`); check job existence/status before reading `return_value()`; results expire after `result_ttl`; handle failed jobs.

**Q11. RAG vs fine-tuning vs long context?**  
RAG injects up-to-date external knowledge at query time with citations and easy updates. Fine-tuning teaches style/format/behaviour, not a reliable way to add frequently changing facts. Long context can stuff many documents but costs more per call and can suffer "lost in the middle" effects. They can be combined.

🧪 Index a PDF into Qdrant, answer with page citations, then expose it via FastAPI + RQ.

---

## 4. Agents & LangGraph

**Q1. What is an AI agent?**  
An LLM-driven system that decides actions in a loop: reason about the goal, call tools, observe results, and repeat until it can answer. Unlike a fixed chain, the control flow depends on the model's decisions.

**Q2. What is tool (function) calling?**  
You describe tools (name, description, parameter schema). The model returns a structured request to call a tool with arguments; *your code* executes it and returns the result to the model. The model never executes code itself.

**Q3. Explain START, PLAN, TOOL, OBSERVE, OUTPUT in a prompted agent loop.**  
START = user input; PLAN = one reasoning step; TOOL = model requests a tool call; OBSERVE = your program's tool result fed back (e.g. as a `developer` message); OUTPUT = final answer. The loop continues until OUTPUT (with a step limit).

**Q4. Prompted JSON agent loop vs native tool calling?**  
The prompted loop relies on the prompt + JSON/Pydantic output to express tool calls and exposes PLAN steps — great for learning. Native tool calling uses provider-supported schemas and structured `tool_calls`, usually more reliable and supports parallel calls.

**Q5. What are LangGraph's State, nodes, edges and conditional edges?**  
State = shared typed data; nodes = functions that read state and return updates; edges = fixed transitions; conditional edges = routing functions that return the next node name based on state. START and END mark entry and exit.

**Q6. What is a reducer? Why `add_messages`?**  
A reducer defines how a node's update combines with existing state. Without one, a returned list replaces the old value; `add_messages` appends new messages (and updates by ID), preserving conversation history.

**Q7. How do you implement model fallback or routing in LangGraph?**  
Add a conditional edge after the first model node: an evaluator decides whether the answer is good (→ end) or not (→ stronger/other model node). This is the evaluator-optimizer / routing pattern.

**Q8. What does a checkpointer do?**  
It persists graph state after each step, keyed by `thread_id`. This enables multi-turn memory across invocations and restarts, human-in-the-loop pause/resume, and recovery from failures. Options: in-memory, SQLite, Postgres, MongoDB.

**Q9. What is `thread_id`?**  
The identifier of one conversation thread. Same `thread_id` → previous state is loaded; different `thread_id` → separate conversation. Typically derived from user/session IDs.

**Q10. Checkpointer vs long-term memory store?**  
Checkpointer = short-term memory within a thread. A store (or mem0) = long-term knowledge shared across threads, e.g. user preferences.

**Q11. What are the security risks of agent tools?**  
Prompt injection and over-privileged tools. An agent with arbitrary shell execution (`os.system`) can be manipulated into harmful commands. Mitigate with least privilege, allow-listed actions, argument validation, sandboxing, and human approval for side effects.

**Q12. How do you prevent infinite agent loops?**  
Max step/recursion limits, timeouts, detecting repeated tool calls, and clear stopping criteria in the prompt.

🧪 Build the weather agent from scratch, then rebuild it with LangGraph + checkpointing.

---

## 5. Memory-Enabled Agents

**Q1. Types of memory in LLM apps?**  
Conversation buffer (messages in the prompt), short-term thread memory (checkpointer), long-term memory (stored facts retrieved when relevant), and external knowledge (RAG).

**Q2. Why not just send the full chat history every time?**  
Cost and latency grow with history, context windows are finite, and irrelevant old messages can distract the model. Summarization, trimming, and selective long-term memory address this.

**Q3. How does mem0 work conceptually?**  
On `add`, an LLM extracts salient facts from the conversation and stores/updates/deletes memories (embeddings in a vector store, optionally relationships in a graph DB). On `search`, it retrieves memories relevant to the current query for that `user_id`, which are injected into the system prompt.

**Q4. Why search memory *before* answering and add *after*?**  
Retrieval personalizes the current answer; adding afterwards records the new turn so future turns benefit.

**Q5. Vector memory vs graph memory?**  
Vector memory retrieves semantically similar facts; graph memory captures entities and relationships (user → works_at → company), helping relational questions. Graph memory adds infrastructure (e.g. Neo4j).

**Q6. Memory privacy considerations?**  
Memories are personal data: scope by user, support deletion, avoid storing secrets, secure database credentials via environment variables, and be transparent about what is remembered.

🧪 Tell the memory agent facts, restart it, and verify it recalls them for the same `user_id` only.

---

## 6. Voice Agents & Full-Stack Serving

**Q1. Describe a cascaded voice agent pipeline.**  
Microphone audio → speech-to-text → LLM generates a text reply → text-to-speech → audio playback. Each stage can be swapped independently.

**Q2. Cascaded vs realtime speech-to-speech?**  
Cascaded is modular and easy to debug but adds latency and loses vocal emotion. Speech-to-speech models process audio directly with lower latency and expressive output, but are more complex and provider-specific.

**Q3. How should prompts differ for voice output?**  
Ask for short, conversational replies without markdown, bullet points, code, URLs or emoji, since they will be spoken aloud.

**Q4. How do you reduce voice latency?**  
Stream each stage (partial transcripts, token streaming, streaming TTS), start speaking early sentences first, use faster models, and keep prompts/history compact.

**Q5. What does `pause_threshold` control in `speech_recognition`?**  
How many seconds of non-speaking audio mark the end of a phrase — i.e. turn-taking / endpointing sensitivity.

**Q6. Why serve LLMs through FastAPI?**  
It exposes model capabilities as HTTP endpoints for web/mobile frontends, with validation (Pydantic), automatic docs (`/docs`), and easy integration with queues, auth and monitoring.

**Q7. Why use Ollama?**  
It runs open models locally (e.g. `gemma:2b`) behind a local API on port 11434, with an OpenAI-compatible endpoint — good for privacy, offline use and zero per-token cost, at the cost of smaller-model quality and local hardware needs.

**Q8. How do you add tools to a voice agent?**  
Transcribe speech, run the agent loop (PLAN/TOOL/OBSERVE/OUTPUT), and send only the final OUTPUT text to TTS.

🧪 Build a voice assistant, then give it the weather tool and make it speak the result.

---

## 7. Hugging Face & Fine-Tuning

**Q1. What does the Transformers `pipeline` do?**  
It bundles tokenizer/processor, model and post-processing for a task (`text-generation`, `image-text-to-text`, `summarization`, …) so you can run inference in a few lines.

**Q2. What is an `image-text-to-text` model?**  
A multimodal model that takes images plus text and generates text (e.g. answering "What animal is on the candy?"). Inputs use chat messages whose `content` is a list of image and text parts.

**Q3. Base vs instruct (`-it`) models?**  
Base models continue text; instruct models are tuned to follow instructions/chat formats and expect the model's chat template.

**Q4. When fine-tune vs use RAG or prompting?**  
Prompting first; RAG for external/changing knowledge; fine-tuning (often LoRA/PEFT) when you need consistent style, format, or domain behaviour that prompting can't reliably achieve, and you have quality training data.

**Q5. Local open models vs hosted APIs?**  
Local: privacy, control, no per-token fees, offline; needs hardware and usually weaker models. Hosted: stronger models and no infra, but cost, data sharing and rate limits.

**Q6. What are gated models?**  
Models that require accepting a license on the Hub and authenticating (`huggingface-cli login` / token) before download.

🧪 Run the Gemma image-text-to-text pipeline and compare with a hosted vision model.

---

## 8. Full-Stack AI System Design (Rapid Fire)

**Q1. Sketch a production RAG chatbot architecture.**  
Frontend → FastAPI backend → (optional queue + workers) → retrieval from vector DB (Qdrant) with hybrid search/reranking → LLM → answer with citations; plus conversation memory (checkpointer/mem0), logging/tracing (LangSmith), evaluation, caching and rate limiting.

**Q2. How do you handle long-running LLM requests in a web API?**  
Streaming (SSE) for progressive output; background jobs + polling/webhooks for heavy tasks; timeouts, retries with backoff, and idempotency keys.

**Q3. How do you control cost?**  
Pick smaller models for easy tasks and route hard ones to bigger models, trim/summarize history, retrieve fewer/better chunks, cache repeated queries/embeddings, count tokens, and batch offline work.

**Q4. How do you evaluate an LLM app?**  
Build a labelled test set; measure retrieval (Hit@K, MRR) and generation (groundedness, relevance, correctness via LLM-as-judge/RAGAS); track latency, cost and user feedback; run regressions before prompt/model changes.

**Q5. Key security practices?**  
Keep keys in env vars, validate inputs/outputs, treat retrieved text and tool outputs as untrusted (prompt injection), least-privilege tools, human approval for risky actions, and per-user data isolation.

**Q6. How do you make a system provider-agnostic?**  
Use OpenAI-compatible endpoints or abstraction layers (LangChain `init_chat_model`), isolate provider config, and test feature differences (structured output, tools) per provider.

---

## 9. LangChain Building Blocks, Chains & Memory Types

*From `generative-ai-mastery/Materials` (LangChain complete notebook).*

**Q1. What is a prompt template and why use one?**  
A reusable prompt with placeholders (e.g. `{cuisine}`) filled with user input at runtime. It separates fixed instructions from variable input, keeps prompts consistent, and makes them easier to maintain and test.

**Q2. What is a chain?**  
A composition of components — prompt template → model → output parser (and possibly more steps). In modern LangChain this is done with LCEL (`prompt | llm | parser`) instead of the legacy `LLMChain`.

**Q3. SimpleSequentialChain vs SequentialChain?**  
Both feed one chain's output into the next. `SimpleSequentialChain` handles a single input/output and returns **only the final** result; `SequentialChain` uses named keys and can return **intermediate** outputs as well. In LCEL, use `RunnablePassthrough.assign(...)` to keep intermediate values.

**Q4. What does temperature do?**  
Controls randomness in token sampling. Low values give focused, repeatable outputs (good for factual tasks, extraction, classification); high values give more diverse, creative outputs with more risk of errors.

**Q5. LLM vs chat model in LangChain?**  
LLMs take and return plain strings; chat models take a list of role-based messages and return a message. Most current models are chat models.

**Q6. ConversationBufferMemory vs ConversationBufferWindowMemory?**  
Buffer memory keeps the whole conversation (complete context, but unbounded growth → cost and context-limit problems). Window memory keeps only the last *k* interactions (bounded, but forgets older information).

**Q7. What other memory strategies exist?**  
Summary memory (summarize older turns), summary-buffer (recent turns verbatim + summary of older ones), token-based trimming, entity memory, and external long-term memory retrieved by relevance (e.g. mem0). Modern LangChain uses message history per `session_id`; LangGraph uses checkpointers per `thread_id`.

**Q8. Why does a chatbot need memory at all if the model is smart?**  
The model is stateless: each request is independent. The application must resend prior messages (or a summary/retrieved memories) for the model to use earlier context.

**Q9. What are the pieces of a LangChain agent?**  
An LLM (reasoning), tools (actions such as search, math, database lookup), and the agent loop that chooses actions, executes them, observes results and repeats until done.

🧪 Build a two-step sequential chain (name → menu) that returns both intermediate and final outputs.

---

## 10. Vector Stores, LlamaIndex & RAG Apps

*From `generative-ai-mastery/Materials` (Chroma, Pinecone, Weaviate demos, website chatbot, RAG demos, LlamaIndex notebooks).*

**Q1. Compare FAISS, Chroma, Qdrant, Pinecone and Weaviate.**  
FAISS is a local similarity-search library (you manage persistence). Chroma is an easy embedded/local vector DB with persistence. Qdrant is a server/cloud DB with strong filtering. Pinecone is fully managed cloud. Weaviate offers schema-based classes, hybrid search, self-hosted or cloud. Choose by scale, ops capacity, filtering needs, cost and data residency.

**Q2. Why persist a vector store?**  
So you don't re-embed documents on every run. Build and persist once (e.g. Chroma `persist_directory`, FAISS `save_local`, LlamaIndex `storage_context.persist()`), then reload for querying.

**Q3. What is a retriever and what does `k` control?**  
A retriever is the interface that returns relevant documents for a query (`vectorstore.as_retriever()`). `k` is how many chunks to return: too few misses context, too many adds noise and cost.

**Q4. What is MMR search?**  
Maximal Marginal Relevance selects results that are relevant to the query but diverse from each other, reducing redundant chunks.

**Q5. Explain `create_stuff_documents_chain` and `create_retrieval_chain`.**  
The stuff chain inserts all retrieved documents into the prompt and asks the LLM. The retrieval chain connects a retriever to a combine-documents chain and returns both `answer` and the retrieved `context`.

**Q6. Stuff vs map-reduce vs refine for combining documents?**  
Stuff: one call with all docs (simple, limited by context size). Map-reduce: answer per chunk, then combine (parallelizable, more calls). Refine: iterate over chunks updating an answer (sequential, more calls).

**Q7. How do you return sources/citations in RAG?**  
Keep metadata (`source`, page) on chunks, request source documents (`return_source_documents=True`, `RetrievalQAWithSourcesChain`, or the `context` field of retrieval chains) and show or cite them with the answer.

**Q8. What are challenges of building a chatbot over websites?**  
Noisy page content (menus, footers), JavaScript-rendered pages, changing content (need re-indexing), and legal/terms restrictions on scraping.

**Q9. LangChain vs LlamaIndex?**  
Both build LLM apps over data. LlamaIndex focuses on data ingestion, indexing and retrieval (`SimpleDirectoryReader`, `VectorStoreIndex`, `as_query_engine`); LangChain offers broader orchestration (chains, agents, integrations). They can be combined.

**Q10. Why separate indexing and querying in projects like the financial news analyzer?**  
Indexing (fetch → load → embed → persist) is slow and only needed when data changes; querying loads the persisted index and answers many questions quickly.

**Q11. Why use `st.cache_resource` in a Streamlit RAG app?**  
Streamlit reruns the script on every interaction; without caching, the documents would be loaded, embedded and indexed again for every question.

**Q12. Why is `allow_dangerous_deserialization=True` needed to load a saved FAISS index?**  
FAISS loading unpickles stored data, which can execute code if the file is malicious. Only load indexes you created or trust.

🧪 Build the same RAG app with FAISS and Chroma; compare setup, persistence and results.

---

## 11. GenAI App Projects & Deployment Patterns

*From `generative-ai-mastery/Materials` (Interview Question Creator, Chainlit OrderBot, Telegram bot, pandas agents).*

**Q1. Describe the Interview Question Creator pipeline.**  
Upload a PDF → extract text → split into large chunks for question generation and small chunks for answer retrieval → generate questions with a refine summarization chain → answer each question with RetrievalQA over a FAISS index → save Question/Answer pairs to CSV for download.

**Q2. Why use different chunk sizes for question generation and answering?**  
Large chunks give the question generator broad context with fewer calls; small chunks give the answer retriever precise, focused context.

**Q3. How does the refine chain work, and what is its trade-off?**  
It generates from the first chunk, then refines the result with each subsequent chunk. It handles long documents, but makes one sequential LLM call per chunk, so it is slower and costlier than a single call.

**Q4. Why use `TokenTextSplitter` instead of a character splitter?**  
It splits by tokens for a given model's tokenizer, matching context-window limits more accurately.

**Q5. What security issue exists with file uploads?**  
Using the client-supplied filename directly can allow path traversal or overwriting files. Sanitize filenames, validate type and size, and store outside executable paths.

**Q6. How do you design a task-oriented chatbot like an OrderBot?**  
A detailed system prompt defines role, conversation steps (greet → collect → summarize → confirm → address → payment), style, and reference data (menu with prices). Keep temperature low, keep per-session history, and verify critical logic (totals) in code.

**Q7. What is wrong with storing conversation history in a global variable?**  
All users share it, so context leaks between users and sessions. Store history per session/user/chat ID.

**Q8. Streamlit vs Chainlit vs FastAPI for LLM apps?**  
Streamlit: quick demos and data apps (watch reruns). Chainlit: chat-first apps with sessions and streaming. FastAPI: production APIs with custom frontends, auth and background jobs.

**Q9. How does a pandas DataFrame agent answer questions?**  
The LLM writes pandas code, the code is executed, and the result is fed back to produce the answer. It can work with several DataFrames passed as a list.

**Q10. Why does `create_pandas_dataframe_agent` require `allow_dangerous_code=True`?**  
Because it executes LLM-generated Python, which can be harmful if manipulated. Use sandboxing, read-only data, and restricted environments.

**Q11. DataFrame agent vs text-to-SQL agent?**  
DataFrame agents operate on in-memory pandas data via Python code; SQL agents query databases via SQL. Both generate and execute code, so both need safety controls (e.g. read-only DB users).

🧪 Build the question-creator pipeline and check 10 generated Q&A pairs for correctness against the PDF.

---

## 12. Open Models, Quantization & Fine-Tuning

*From `generative-ai-mastery/Materials` (HF + LangChain, Falcon, Llama 2, llama.cpp, QLoRA, fine-tuned classification).*

**Q1. Hosted HF inference vs local pipelines vs llama.cpp?**  
Hosted: no GPU needed but network/cost/limits. Local Transformers pipelines: full control and privacy but need hardware. llama.cpp with quantized models: efficient CPU/consumer-GPU inference with some quality loss.

**Q2. What is quantization?**  
Representing model weights with fewer bits (e.g. 8-bit, 4-bit) to cut memory and increase speed, trading off some accuracy. NF4 is a 4-bit data type designed for normally distributed weights.

**Q3. GGML vs GGUF?**  
File formats for llama.cpp models; GGUF replaced GGML and is the current standard.

**Q4. Explain `top_k`, `top_p`, `do_sample` and `repeat_penalty`.**  
`do_sample=False` picks the most likely token (greedy). With sampling, `top_k` limits candidates to the k most likely tokens, `top_p` limits to the smallest set whose probabilities sum to p, and `repeat_penalty` discourages repetition.

**Q5. Why do chat templates matter for open models?**  
Instruct models were trained with specific formats (e.g. Llama 2 `[INST] ... [/INST]`, Mistral `<|USER|> ... <|ASSISTANT|>`). Wrong formatting reduces quality. Use `apply_chat_template`.

**Q6. What is LoRA?**  
Low-Rank Adaptation freezes the pretrained weights and trains small low-rank matrices inserted into layers, drastically reducing trainable parameters and memory.

**Q7. What is QLoRA?**  
LoRA applied to a base model loaded in 4-bit precision (with techniques such as NF4, double quantization and paged optimizers), enabling fine-tuning of large models on modest GPUs.

**Q8. What do LoRA `r` and `lora_alpha` control?**  
`r` is the rank (capacity) of the adapter matrices; `lora_alpha` scales their contribution. Higher rank = more trainable parameters.

**Q9. Why merge LoRA adapters after training?**  
Merging (`merge_and_unload`) produces a standalone model with adapter weights folded in, simplifying deployment. Alternatively, keep adapters separate and load them on the base model, which allows swapping task adapters.

**Q10. What is `SFTTrainer`?**  
A TRL trainer for supervised fine-tuning on instruction/chat datasets, with PEFT integration and options like packing.

**Q11. How do you prepare data for fine-tuned classification, and why use a separator?**  
Use prompt (text) + completion (label) examples, e.g. JSONL. A consistent separator marks the end of the input so the model learns to output the label; at inference, append the same separator, use temperature 0 and a short `max_tokens`.

**Q12. What are `logprobs` useful for in classification?**  
They show the model's confidence for candidate labels, useful for thresholding and analysis.

**Q13. Fine-tuning vs RAG vs prompting — how to choose?**  
Prompting for quick behaviour changes; RAG for external, changing knowledge with citations; fine-tuning for consistent style/format/task behaviour when you have quality data.

🧪 Fine-tune with QLoRA, then compare base vs fine-tuned outputs on the same prompts using the correct chat template.

---

## 13. Spot the Bug & Production Debugging Scenarios

Realistic code-review and debugging scenarios inspired by actual pitfalls in the reference notebooks and apps. For each: find the root cause, then the fix.

**S1. Queued RAG job returns a coroutine object instead of an answer.**  
*Symptom:* `/job-status` returns something like `<coroutine object process_query ...>` or an error serializing it.  
*Root cause:* The worker function is declared `async def`, but RQ calls jobs synchronously, so it gets a coroutine object that never runs.  
*Fix:* Make the job a plain `def`, or run the coroutine inside a sync wrapper with `asyncio.run(...)`.

**S2. `/job-status` crashes with `AttributeError: 'NoneType' object has no attribute 'return_value'`.**  
*Root cause:* `queue.fetch_job(job_id)` returned `None` (unknown or expired ID), and the code calls methods on it.  
*Fix:* Check for `None` → return 404; return `job.get_status()` along with the result; handle `failed` jobs.

**S3. Users see each other's conversation context in a Chainlit or Telegram bot.**  
*Root cause:* History is stored in a module-level global (`messages = [...]`, or a single `Reference` object), shared by all sessions.  
*Fix:* Store history per session (`cl.user_session`) or per `chat.id`; initialize it in a per-session hook like `@cl.on_chat_start`.

**S4. A bot only remembers the immediately previous reply.**  
*Root cause:* Only the last assistant message is kept and resent, instead of the conversation history.  
*Fix:* Keep the running list of user/assistant messages (trim or summarize when long).

**S5. Uploaded file overwrites server files or writes outside the upload folder.**  
*Root cause:* The server saves uploads using the client-provided filename, which can contain `../` or collide with existing files.  
*Fix:* Generate a server-side name (UUID), validate extension/MIME type and size, and verify the resolved path stays inside the upload directory.

**S6. Two users generate interview questions at the same time and one gets the other's results.**  
*Root cause:* Output is always written to the same `static/output/QA.csv`.  
*Fix:* Use unique output filenames per request/job and return that path.

**S7. Answers file keeps growing with duplicate Q&A pairs after each run.**  
*Root cause:* The experiment writes answers with append mode (`open("answers.txt", "a")`).  
*Fix:* Use write mode (`"w"`) per run, or write to a new file per job.

**S8. Interview questions pipeline is slow or times out for large PDFs.**  
*Root cause:* The refine chain makes sequential LLM calls per chunk, and each question triggers a RetrievalQA call — all inside a synchronous HTTP request.  
*Fix:* Run in a background worker/queue, limit question count, use structured outputs, and cache results.

**S9. Some PDF pages produce empty text.**  
*Root cause:* Scanned/image-only pages have no extractable text.  
*Fix:* Filter empty pages; use OCR for scanned documents.

**S10. RAG answers cite the wrong page or have no source.**  
*Root cause:* Metadata was lost — e.g. concatenating all pages into one string before splitting, or using a splitter that doesn't carry metadata.  
*Fix:* Split the loaded `Document` objects (`split_documents`) so `source`/`page` metadata is preserved, and include it in the prompt.

**S11. Retrieval suddenly returns nonsense after switching embedding models.**  
*Root cause:* The index was built with one embedding model and queried with another (different vector space, possibly different dimension).  
*Fix:* Use the same embedding model for indexing and querying; re-index when changing models; ensure index dimension matches.

**S12. Pinecone upsert fails with a dimension error.**  
*Root cause:* Index dimension doesn't match the embedding size (e.g. 1536 for `text-embedding-ada-002`).  
*Fix:* Create the index with the embedding model's dimension.

**S13. Chroma collection keeps returning duplicate chunks.**  
*Root cause:* Indexing was run multiple times against the same persisted collection without stable IDs.  
*Fix:* Check collection counts, use deterministic IDs / upserts, or rebuild the collection.

**S14. A Weaviate demo wipes data in a shared cluster.**  
*Root cause:* `client.schema.delete_all()` deletes every collection.  
*Fix:* Delete only the target collection, guard destructive calls behind environment checks.

**S15. Streamlit RAG app gets slower and costs more with each question.**  
*Root cause:* Streamlit reruns the script on each interaction, rebuilding and re-embedding the vector store every time.  
*Fix:* Cache setup with `@st.cache_resource`, or load a persisted index.

**S16. Function-calling code is a security risk and returns wrong results.**  
*Root cause:* Arguments parsed with `eval()`, and the function result message contained the input location rather than the function's output.  
*Fix:* Use `json.loads`; append the actual tool output; use `role: "tool"` with `tool_call_id` in the modern API.

**S17. Agent executes a destructive shell command.**  
*Root cause:* The tool registry exposes `run_command` backed by `os.system`, so the model (or injected text) can run anything.  
*Fix:* Remove arbitrary command execution; allow-list safe operations; sandbox; require human approval.

**S18. DataFrame agent produces inconsistent answers.**  
*Root cause:* LLM-generated pandas code may misinterpret columns or modify data; results vary with sampling.  
*Fix:* Use `temperature=0`, inspect code with `verbose=True`, describe columns, run on copies, and sandbox execution.

**S19. Fine-tuned Llama model outputs look like the base model.**  
*Root cause:* Only LoRA adapters were saved, but inference loaded the wrong weights, or the adapters weren't applied/merged; or the prompt didn't use the training chat template.  
*Fix:* Load base + adapters (`PeftModel.from_pretrained`) or the merged model; format prompts with `[INST] ... [/INST]`; compare against base outputs.

**S20. Fine-tuning runs out of GPU memory.**  
*Root cause:* Full-precision base model, large batches/sequence lengths, or KV cache enabled.  
*Fix:* 4-bit loading (QLoRA), gradient checkpointing with `use_cache=False`, smaller batch with gradient accumulation, paged optimizer.

**S21. Fine-tune results query returns `404 No fine-tune job`.**  
*Root cause:* Wrong or stale job ID.  
*Fix:* Use the ID returned when the job was created; list jobs to confirm.

**S22. Flask demo leaks an interactive debugger to the internet.**  
*Root cause:* `app.run(..., debug=True)` with `host="0.0.0.0"`.  
*Fix:* Disable debug in production; run behind a production WSGI/ASGI server.

**S23. Secrets leaked in a public repo.**  
*Root cause:* Hardcoded API keys (seen in reference notebooks, including fallback defaults).  
*Fix:* Load from environment variables, add `.env` to `.gitignore`, scan commits, rotate exposed keys.

**S24. Agent loop never finishes.**  
*Root cause:* The model keeps emitting PLAN/TOOL steps and the loop has no limit.  
*Fix:* Add `MAX_STEPS`, timeouts, and detection of repeated tool calls.

🧪 Pick three scenarios, reproduce them in a small script, and write the fix.

---

## 14. Deep-Dive Follow-ups (Iteration 2)

**Q1. What do similarity scores mean, and can you compare them across vector stores?**  
They express closeness between query and chunk vectors, but the scale depends on the metric (cosine similarity, dot product, L2 distance) and store implementation. For distances lower is better; for similarities higher is better. Don't compare raw scores across different stores/metrics without checking.

**Q2. Why might top-k retrieval include irrelevant chunks?**  
Top-k always returns k results, even if nothing is truly relevant. Use score thresholds, better retrieval (hybrid + reranking), and prompts that allow "I don't know".

**Q3. What are Pinecone namespaces used for?**  
Partitioning vectors within an index (e.g. per tenant/environment) so queries and deletes can target one partition.

**Q4. Query engine vs chat engine in LlamaIndex?**  
A query engine answers single questions over the index; a chat engine maintains conversation history and typically rewrites follow-up questions into standalone queries using context.

**Q5. What are LlamaIndex response modes?**  
Strategies for turning retrieved nodes into an answer: `compact`, `refine`, `tree_summarize`, `simple_summarize`, `no_text`. They trade LLM calls, latency and completeness.

**Q6. What is in `response.source_nodes`?**  
The retrieved nodes with similarity scores and metadata — useful for citations, debugging retrieval, and evaluation.

**Q7. What does LoRA `target_modules` control?**  
Which layers get trainable adapters (e.g. attention projections `q_proj`, `v_proj`, optionally MLP projections). More modules → more capacity and trainable parameters.

**Q8. Why set `use_cache=False` during fine-tuning?**  
The generation KV cache conflicts with gradient checkpointing and wastes memory during training.

**Q9. Why merge LoRA adapters into an FP16 copy of the base model?**  
Merging into 4-bit quantized weights would lose precision; reloading the base in FP16 and merging gives a clean standalone model.

**Q10. How do you convert logprobs to probabilities?**  
Exponentiate: `p = exp(logprob)`. Compare candidate label probabilities to judge confidence.

**Q11. How do you keep state per session in Chainlit?**  
Initialize it in `@cl.on_chat_start` and read/write with `cl.user_session.get/set`.

**Q12. Polling vs webhooks for Telegram bots?**  
Long polling repeatedly asks Telegram for updates (simple, good for dev). Webhooks have Telegram push updates to your HTTPS endpoint (efficient for production).

**Q13. Why prefer `UploadFile` over raw `bytes` for uploads?**  
`UploadFile` streams to a spooled temporary file, avoiding loading large files entirely into memory, and exposes filename/content type.

**Q14. Why can joining PDF pages into one string hurt RAG?**  
It discards per-page metadata, so answers can't cite pages accurately.

---

## 15. Materials Project Follow-ups (Iteration 3)

See [Materials Project Deep Dive](05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md).

**Q1. Why should financial news HTML files be filtered before indexing?**  
Many downloaded pages contain only boilerplate (related tickers, copyright footers). Indexing them adds noise that can fill top-k results. Drop very short documents and attach ticker/date metadata parsed from filenames.

**Q2. Why can a query for `NVDA` miss relevant Nvidia articles?**  
Articles usually use the company name, not the ticker. Expand the query with the company name or filter by ticker metadata extracted from filenames.

**Q3. What changes when moving a RAG app from OpenAI to Gemini?**  
Mainly embeddings, LLM and API key (`GOOGLE_API_KEY`). The index must be rebuilt with the new embedding model — vectors from different models are not comparable.

**Q4. What is wrong with the reference Flask Whisper demo saving the upload and then opening `static/Recording.mp3`?**  
It always transcribes the hardcoded file, ignoring the upload. Open the saved file (with a generated name) instead, validate type/size, and delete temp files afterwards.

**Q5. Why does a refine prompt include "If the context is not helpful, provide the original questions"?**  
So later chunks cannot erase questions generated from earlier chunks; the running result is preserved and only extended when needed.

**Q6. Why does refine-chain cost grow with document length, and why can't it be parallelised?**  
Each chunk is one LLM call, and each call depends on the running output of the previous one, so calls are sequential. Map-reduce processes chunks independently and can run in parallel.

**Q7. Why is storing only the last assistant reply poor Telegram bot memory?**  
The user's previous messages are lost, and one global value is shared by all chats. Keep full per-`chat.id` history with both roles, trimmed to a budget.

**Q8. When do you use `text2text-generation` vs `text-generation` pipelines?**  
`text2text-generation` for seq2seq encoder-decoder models (FLAN-T5); `text-generation` for decoder-only models (Falcon, Llama).

## 16. LangChain 1.0, Runnables, Retrieval & Agents (Cross-Repo)

*From [sourangshupal/genai-langchain-tutorials](https://github.com/sourangshupal/genai-langchain-tutorials) (Sourangshu Pal, Krish Naik Academy), [telusko-aliens/agentic-ai-engineering-with-python](https://github.com/telusko-aliens/agentic-ai-engineering-with-python) (Telusko), and [yash9614/agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path). Guides: [LangChain 1.0 Runnables, Loaders & Splitters](02-LangChain-Basics/LANGCHAIN-1-RUNNABLES-LOADERS-AND-SPLITTERS.md) · [LangChain Retrieval Patterns](03-RAG-Systems/LANGCHAIN-RETRIEVAL-PATTERNS.md) · [LangChain Agents, Middleware & Deep Agents](04-Agents-and-LangGraph/LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md).*

### Runnables, LCEL & models

**L1. What is a Runnable, and which methods does every Runnable share?**  
The common interface behind prompts, models, parsers, retrievers and chains: `invoke` (one input), `batch` (many inputs, can run in parallel), `stream` (output chunks), and async `ainvoke`/`abatch`/`astream`. Because the interface is uniform, components compose with `|`, and a whole chain can itself be invoked, batched or streamed.

**L2. What does `RunnableLambda` do?**  
It wraps a plain Python function as a Runnable so it can be piped into a chain, for example turning retrieved `Document`s into context text. Gotcha: the function must accept the type the previous step outputs.

**L3. What does a dict of runnables do in `{"context": retriever | format_docs, "question": RunnablePassthrough()}`?**  
The dict runs each value on the same input and returns a dict with those keys, matching the prompt variables. `retriever | format_docs` produces context text; `RunnablePassthrough()` forwards the question unchanged. Gotcha: if the prompt expects different variable names, the chain fails or fills the wrong values.

**L4. When would you use `RunnableParallel`?**  
When independent steps should run on the same input and their results be combined, e.g. querying Wikipedia and arXiv retrievers at once. It cuts latency versus sequential calls. Gotcha: merge and deduplicate results or the context fills with repeats and conflicts.

**L5. Why use LangChain chat models instead of provider SDKs?**  
One interface across providers (`ChatOpenAI`, `ChatHuggingFace`, `ChatOllama`), so prompts, parsers, tools and agents do not change when you switch models. Trade-off: an extra abstraction layer, and provider-specific features may lag behind the SDK.

**L6. `StrOutputParser` vs `JsonOutputParser` vs `with_structured_output`?**  
`StrOutputParser` returns plain text. `JsonOutputParser` parses JSON but does not validate keys or types. `with_structured_output(Model)` returns a validated Pydantic object. Use validated output when results drive code such as routing or actions.

**L7. Why track `usage_metadata` on responses?**  
It reports input, output and total tokens per call, which is how you measure and control cost — important for agents that make many calls per request.

**L8. Why do older LangChain tutorials fail to import on LangChain 1.0?**  
Legacy classes such as `LLMChain`, `AgentExecutor`, `initialize_agent` and `RetrievalQA` moved to `langchain-classic` or were removed. Use `prompt | llm` and `create_agent`, and pin versions.

### Documents, loaders & splitters

**L9. Why does `Document` metadata matter?**  
It stores `source`, `page` and other fields used for citations, metadata filtering, debugging retrieval and access control. `split_documents` copies metadata to each chunk; losing it makes answers uncitable.

**L10. `.load()` vs `.lazy_load()`?**  
`.load()` returns all documents in memory; `.lazy_load()` yields them one at a time, better for large PDFs or many files. Gotcha: a lazy generator can be consumed only once.

**L11. How do you load specific fields from nested JSON?**  
`JSONLoader` with a **jq** expression, e.g. `jq_schema=".articles[]"` or `".articles[].content"`; it needs the `jq` package. Gotcha: a wrong path silently returns empty or unexpected documents, so inspect the first results.

**L12. Why is `RecursiveCharacterTextSplitter` the usual default?**  
It tries separators in order (paragraphs, lines, sentences, words) and only falls back to smaller units when needed, keeping related text together better than a single-separator `CharacterTextSplitter`. Use `from_language(...)` for code and `HTMLHeaderTextSplitter` for HTML sections.

**L13. What does chunk overlap do, and what is the trade-off?**  
It repeats text between neighbouring chunks so information split across a boundary survives in at least one chunk. Cost: more chunks, storage, embedding cost and duplicate passages.

**L14. How does Pydantic `args_schema` protect a tool?**  
It validates arguments before the tool runs: `Field(gt=0)`, `Literal[...]`, `min_length`, validators. Invalid model-generated arguments are rejected early instead of causing wrong results or errors inside the tool. Field descriptions also tell the model what to pass.

### Vector stores, retrievers & retrieval quality

**L15. InMemoryVectorStore vs FAISS vs Chroma?**  
In-memory: simplest, lost on exit. FAISS: fast local search, saved to disk. Chroma: easy persistence and metadata filtering. For multi-user production, a database-backed store such as pgvector or Qdrant is often easier to operate.

**L16. Why does loading a saved FAISS index need `allow_dangerous_deserialization=True`?**  
The docstore is loaded with **pickle**, and unpickling can execute code if the file is malicious. Only load indexes you created or trust.

**L17. ArxivRetriever vs WikipediaRetriever vs TavilySearchAPIRetriever?**  
arXiv for academic papers; Wikipedia for general knowledge and definitions (multilingual via `lang`); Tavily for real-time web results (needs an API key, costs per call). Combine with a vector-store retriever for private data, limit `k`, cache, and keep source attribution.

**L18. How do you build multi-source RAG in LCEL?**  
`RunnableParallel` over the retrievers, merge and format documents, then `{"context": multi | format_docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()`. Gotchas: conflicting sources — ask for citations; web content is untrusted and may contain prompt injection.

**L19. Score-based fusion vs Reciprocal Rank Fusion?**  
The fusion tutorial min-max normalizes BM25 and vector scores and combines them with `alpha`. Min-max depends on the current result set, so it is sensitive to outliers and candidate count. RRF uses only ranks, avoiding scale issues and being more robust, but ignores how much better one result scored.

**L20. LLM reranking vs cross-encoder reranking?**  
An LLM rates each document's relevance (flexible, but slower and costs per document, scores can vary). A cross-encoder scores `(query, document)` pairs together (usually faster at scale, consistent). Both rerank a candidate set retrieved cheaply first.

**L21. Query rewriting vs step-back vs decomposition vs HyDE?**  
Rewriting reformulates a vague query; step-back asks a broader question for background; decomposition splits multi-part questions into sub-queries; HyDE embeds a hypothetical answer instead of the short query. Each adds LLM calls, so measure whether the retrieval gain is worth the latency and cost.

**L22. What are the trade-offs of local RAG with Ollama?**  
Data stays on your machine and there are no per-token API costs, using local embeddings (`nomic-embed-text`) and a local chat model. Cost: hardware, setup, and usually lower quality than strong hosted models; small models are weaker at following instructions and tool calling.

**L23. RAGAS faithfulness vs answer relevancy?**  
Faithfulness: the answer's claims are supported by the retrieved context (extract claims, verify, supported fraction). Answer relevancy: the answer addresses the question (generate questions from the answer and compare with the original). An answer can be faithful but irrelevant, or relevant but unfaithful.

### Tools, `create_agent` & middleware

**L24. What does `bind_tools` do, and what does it not do?**  
It lets the model return structured `tool_calls` (name, args, id). It does **not** execute tools; your loop or `create_agent` runs them and returns `ToolMessage`s.

**L25. Describe the manual tool-calling loop.**  
Send messages to the tool-bound model; if the reply has `tool_calls`, run each tool and append its `ToolMessage` linked by `tool_call_id`; call the model again; stop when there are no tool calls or a step limit is hit. Missing `ToolMessage`s make the model repeat calls or answer without data.

**L26. Prompt-based ReAct vs native tool calling?**  
Legacy `AgentExecutor` + prompt ReAct makes the model write Thought/Action text that code parses; format deviations break parsing, instructions repeat each step, and arguments are not validated. Native tool calling returns structured calls, so execution is reliable.

**L27. Why is an `eval`-based calculator tool risky even with a character allow-list?**  
The input comes from a model influenced by users or retrieved text. An allow-list blocks names, but `eval` still executes expressions built from allowed characters and is an unsafe default. Parse with `ast.parse` and evaluate only numeric constants and arithmetic operators.

**L28. How does `create_agent` keep memory across turns?**  
Pass a `checkpointer` (e.g. `InMemorySaver()`) and `config={"configurable": {"thread_id": ...}}`. State is stored per thread. Gotchas: one thread id shared by users mixes conversations; in-memory savers are lost on restart.

**L29. Where is structured output in a `create_agent` result?**  
With `response_format=Model`, under `result["structured_response"]`. Use it instead of parsing the last message text, and handle cases where it is missing.

**L30. What is agent middleware, and what hooks does it offer?**  
Plug-in code that intercepts the agent loop: `before_model`, `wrap_model_call`, `after_model`, `wrap_tool_call`, and `dynamic_prompt`. Uses include routing models, selecting tools, personalising prompts, retries, PII redaction, summarization and approvals without rewriting the loop.

**L31. How can middleware enforce least privilege for tools?**  
Dynamic tool selection offers only the tools relevant to the request, so sensitive tools (refunds, cancellations) are not available when unneeded. Gotcha: keyword rules can hide a tool the user actually needs.

**L32. How does `HumanInTheLoopMiddleware` pause and resume?**  
`interrupt_on={"tool": True}` pauses before that tool; with `version="v2"` the pause is on `result.interrupts`. Resume with `Command(resume={"decisions": [{"type": "approve"}]})` on the **same thread id**. A checkpointer is required to save the paused state. Decisions can approve, edit or reject.

**L33. What do `trigger` and `keep` mean in `SummarizationMiddleware`?**  
`trigger=("messages", 8)` starts summarizing when history exceeds 8 messages; `keep=("messages", 4)` keeps the 4 newest verbatim. Trade-off: fewer tokens vs losing older details; store critical facts in state if needed.

**L34. How does `PIIMiddleware` handle personal data?**  
Strategies: `redact`, `mask`, or `block` (raises `PIIDetectionError`). Built-in detectors may miss local formats (e.g. phone numbers), so add a custom `detector` and test with real examples.

**L35. What does a deep agent add on top of `create_agent`?**  
Planning (`write_todos`), a virtual filesystem to offload intermediate results, subagents via a `task` tool with isolated context, and context management. Built on LangChain and LangGraph. Start with `create_agent`; use deep agents for long, open-ended, multi-step work.

**L36. CrewAI vs LangGraph — when would you pick each?**  
CrewAI: high-level roles, tasks, crews and flows — quick role-based collaboration. LangGraph: explicit state graph with nodes, edges, reducers, `Command` and `Send` — fine-grained control, custom loops and HITL. `create_agent` runs on the LangGraph runtime.

🧪 **Practice:** Answer L1–L36 out loud, then draw the LCEL RAG chain and the tool-calling loop from memory.

---

## 17. LangChain Spot the Bug Scenarios (Cross-Repo)

Continues the numbering from [section 13](#13-spot-the-bug--production-debugging-scenarios) (S1–S24). Scenarios are grounded in pitfalls from the Telusko and Sourangshu Pal tutorials.

**S25. HITL approval never resumes.**  
*Bug:* The agent pauses on `thread_id="hitl-demo"`, and the approval is sent with `thread_id="hitl-approve"`.  
*Why it breaks:* The paused state is saved under the original thread; the new thread has nothing to resume.  
*Fix:* Resume with the same `thread_id` and `Command(resume={"decisions": [{"type": "approve"}]})`.

**S26. `HumanInTheLoopMiddleware` without a checkpointer.**  
*Bug:* `create_agent(model=llm, tools=[send_notification], middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_notification": True})])`.  
*Why it breaks:* There is no saved state to resume from after the interrupt.  
*Fix:* Add `checkpointer=InMemorySaver()` (or a persistent one) and pass a `thread_id`.

**S27. Structured output read from the last message.**  
*Bug:* `Reply.model_validate_json(result["messages"][-1].content)` when `response_format=Reply` is set.  
*Why it breaks:* The validated object is in `result["structured_response"]`; the last message content may be empty or not JSON.  
*Fix:* `reply = result["structured_response"]`.

**S28. Retriever output fed straight into a text prompt.**  
*Bug:* `{"context": retriever, "question": RunnablePassthrough()}` with a prompt expecting `context` as text.  
*Why it breaks:* The retriever returns a list of `Document`s, so the prompt receives a list representation.  
*Fix:* `"context": retriever | format_docs`.

**S29. Loading an untrusted FAISS index.**  
*Bug:* `FAISS.load_local("downloaded_index", embeddings, allow_dangerous_deserialization=True)`.  
*Why it breaks:* Loading unpickles data, which can execute arbitrary code.  
*Fix:* Load only indexes you built or trust; otherwise rebuild from source documents.

**S30. Calculator tool uses `eval`.**  
*Bug:* `return str(eval(expression))` after a character allow-list check.  
*Why it breaks:* Model-provided expressions are executed by Python's evaluator; allow-lists are easy to get wrong.  
*Fix:* Parse with `ast.parse(expression, mode="eval")` and evaluate only numbers and arithmetic operators.

**S31. Deprecated retriever method.**  
*Bug:* `docs = retriever.get_relevant_documents(query)` on LangChain 1.0+.  
*Why it breaks:* Retrievers are Runnables; the old method is deprecated or removed.  
*Fix:* `docs = retriever.invoke(query)`.

**S32. Legacy imports on LangChain 1.0.**  
*Bug:* `from langchain.chains import LLMChain` or `from langchain.agents import initialize_agent`.  
*Why it breaks:* These moved to `langchain-classic` or were removed, causing `ImportError`.  
*Fix:* Use `prompt | llm` and `from langchain.agents import create_agent`; pin versions.

**S33. Loop counter incremented outside the loop.**  
*Bug:* In the Telusko `tool_calling_loop.py`, `step += 1` is placed after the loop body.  
*Why it breaks:* `step` never advances inside the loop, so a safety limit based on it would never trigger and the agent could loop forever.  
*Fix:* Increment inside the loop, or use `for step in range(MAX_STEPS)`.

**S34. Tool result not returned to the model.**  
*Bug:* The loop runs the requested tool but does not append the `ToolMessage`.  
*Why it breaks:* The model never sees the result, so it repeats the call or answers without the data.  
*Fix:* Append each `ToolMessage` (linked to the call id) before the next model call.

**S35. Tool reads data from a relative path.**  
*Bug:* `lookup_product` calls `pd.read_csv("sample_data/products.csv")`, and the app starts from another directory.  
*Why it breaks:* Relative paths resolve against the working directory, causing `FileNotFoundError`.  
*Fix:* Build paths from `Path(__file__).parent`, or load data once at startup.

**S36. Product lookup drops short keywords.**  
*Bug:* `words = [w for w in query.lower().split() if len(w) >= 4]`.  
*Why it breaks:* Queries like "TV" or "USB" produce no words, so the tool reports no products.  
*Fix:* Keep short known terms or use normalized token/substring matching.

**S37. Agent memory lost between turns.**  
*Bug:* A `create_agent` agent without a checkpointer, or a new `thread_id` on each call.  
*Why it breaks:* Each call starts with no stored state.  
*Fix:* Add a checkpointer and reuse the same `thread_id` per conversation.

**S38. Dynamic model routing picks the cheap model for hard questions.**  
*Bug:* Routing middleware checks keywords on `request.messages[-1]`, which may be a `ToolMessage`.  
*Why it breaks:* Tool results do not contain the user's question, so the hard-question keywords are missed.  
*Fix:* Find the latest `HumanMessage` before applying routing rules.

🧪 Pick three scenarios, reproduce them in a small script, and write root cause → fix.

---

## 18. RAG Bootcamp: Important RAG Concepts, LangGraph RAG & LangSmith (Answered)

*From [yash9614/Ultimate-gar-Bootcamp-Using-angchain-angGraph-Lngsmith](https://github.com/yash9614/Ultimate-gar-Bootcamp-Using-angchain-angGraph-Lngsmith). Guides: [RAG Bootcamp: Ingestion, Multimodal & Alternatives](03-RAG-Systems/RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md) · [LangGraph RAG Architectures & LangSmith Evaluation](04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md).*

### Ingestion, chunking & retrieval

**R1. Why convert every data source into LangChain `Document` objects?**  
A `Document` gives one format (`page_content` + `metadata`) for text, PDF, Word, CSV, JSON and SQL sources, so splitting, embedding, retrieval, filtering and citations work the same way regardless of source. Keep source details (file, page, row) in metadata.

**R2. `PyPDFLoader` vs `PyMuPDFLoader`?**  
`PyPDFLoader` is simple, reliable for standard text PDFs and preserves page numbers. `PyMuPDFLoader` is fast and often extracts text more accurately. Either way, clean ligatures (`ﬁ`) and extra whitespace before splitting and embedding.

**R3. Row-based CSV loading vs custom CSV processing?**  
`CSVLoader` makes one document per row: simple and good for record lookups, but it loses table context. Custom pandas processing can combine columns into descriptive sentences and attach metadata, which improves retrieval for analytical questions.

**R4. How does threshold-based semantic chunking work?**  
Split into sentences, embed each sentence, compare neighbouring sentences by cosine similarity, and keep grouping while similarity is at least a threshold (e.g. 0.7); otherwise start a new chunk. Higher threshold → smaller, tighter chunks. Trade-off: follows topic boundaries but needs sentence embeddings and produces variable-size chunks.

**R5. What is MMR and when does it help?**  
Maximal Marginal Relevance selects results that are relevant to the query but different from each other, reducing near-duplicate chunks. It helps when top-k similarity returns redundant passages. Trade-off: diversity can include less directly relevant chunks; tune `lambda_mult` and `fetch_k`.

**R6. How does HyDE improve retrieval?**  
The LLM writes a hypothetical answer to the question, and that answer (closer in style to documents) is embedded and used for search instead of the short question. It helps short or vague queries, but adds an LLM call and can mislead retrieval if the hypothetical answer is wrong. The bootcamp uses `HypotheticalDocumentEmbedder`.

**R7. Query expansion vs query decomposition?**  
Expansion adds related terms or alternative phrasings to retrieve more candidates. Decomposition breaks a complex question into sub-questions, answers each with retrieval, and combines the results. Both add LLM calls; decomposition suits multi-part questions.

### Multimodal, vectorless, caching & graph Q&A

**R8. How does CLIP enable multimodal RAG over PDFs with images?**  
CLIP embeds text and images into the same vector space, so text chunks and images can be stored in one index and searched with a text query. Retrieved text and images are then sent to a vision-capable model. Gotchas: CLIP truncates text at 77 tokens, so keep text chunks short; keep image data available for the generation step.

**R9. What is vectorless RAG (PageIndex), and how does it differ from vector RAG?**  
PageIndex builds a hierarchical tree of a document's sections. At query time an LLM reasons over the tree (titles and summaries) and selects the relevant `node_id`s, instead of comparing embeddings. It follows document structure and suits long structured documents, but adds an LLM call per retrieval and depends on tree quality.

**R10. What is expert-guided retrieval in PageIndex?**  
Domain routing rules added to the retrieval prompt, e.g. "risk factor queries → Part I, Item 1A". They encode expert knowledge about where answers live without fine-tuning embeddings.

**R11. What is Cache-Augmented Generation (CAG)?**  
A retrieval-free approach: preload relevant documents into the model's context window, precompute the KV cache, and reuse it during inference, avoiding retrieval at query time. It suits knowledge that fits in context and changes rarely; large or frequently changing corpora still need retrieval.

**R12. Exact-match cache vs semantic cache in front of RAG?**  
An exact-match cache keys on the exact query string, so small wording changes miss. A semantic cache embeds the normalized question and returns a previous answer if the nearest cached question is within a distance threshold. Trade-off: more hits, but risk of returning an answer to a different question if the threshold is too loose.

**R13. How does `GraphCypherQAChain` answer questions over Neo4j?**  
It gives the LLM the graph schema, asks it to generate a Cypher query for the question, runs the query, and uses the results to write the answer. Few-shot examples of question → Cypher pairs improve query accuracy. Graph Q&A suits relationship and aggregation questions.

### LangGraph RAG architectures

**R14. Why implement RAG as a LangGraph graph?**  
Nodes (retrieve, generate, grade, rewrite) and shared state make it easy to add conditional routing, retries, reflection, memory and tracing. A plain chain is simpler for fixed pipelines but harder to extend with loops and decisions.

**R15. What makes RAG "agentic"?**  
The system can decide whether and where to retrieve, choose among retrieval tools, and retry or reflect on results, instead of always retrieving once. In the bootcamp, retriever tools for different sources are bound to an agent, and a relevance grader decides between generating and rewriting.

**R16. Explain Corrective RAG (CRAG).**  
Retrieve → grade each document for relevance → if documents are irrelevant, rewrite the question and run web search, appending results → generate. It improves answers when the index lacks information, at the cost of grader calls, search cost and untrusted web content.

**R17. How does Adaptive RAG extend CRAG?**  
It adds a router that sends the question to web search or the vector store first, and after generation checks whether the answer is grounded (hallucination grader) and whether it addresses the question (answer grader). Not grounded → regenerate; grounded but not useful → rewrite the query and retry.

**R18. Self-reflection vs iterative retrieval in RAG?**  
Self-reflection has the LLM critique its own answer and retry if unsatisfied. Iterative retrieval additionally **refines the query** based on the incomplete answer before retrieving again. Both should use an attempt limit.

**R19. What is chain-of-thought / query-planning RAG?**  
A planner breaks a complex question into reasoning steps or sub-questions, retrieval runs for each, and a responder synthesizes the final answer. It helps multi-part questions but adds planning calls, retrievals and duplicate documents.

**R20. How do you synthesize answers from multiple sources?**  
Retrieve from each source (internal docs, transcripts, Wikipedia, arXiv), keep results in separate state fields, then prompt the model with labelled sections so it can merge and attribute information. Independent retrievals can run in parallel.

**R21. How does RAG keep conversation memory in LangGraph?**  
Compile the graph with a checkpointer and pass a `thread_id`; message history is saved per thread so follow-ups use earlier turns. Use persistent storage for production and separate threads per user.

**R22. Network vs supervisor vs hierarchical multi-agent RAG?**  
Network: agents hand off to each other. Supervisor: one router delegates to specialist agents (e.g. research, math). Hierarchical: supervisors manage teams of agents. More structure helps complex tasks but adds calls, latency and debugging complexity.

### Guardrails, gateway & LangSmith

**R23. Deterministic vs model-based guardrails?**  
Deterministic guardrails use rules, regex or keyword lists: fast and predictable but easy to bypass with paraphrases. Model-based guardrails use an LLM classifier: flexible but slower, costlier and imperfect. Production systems often layer both, on input and output.

**R24. Where can guardrails run in a LangChain agent?**  
Before the agent (input filter), via middleware such as PII redaction and human-in-the-loop approval, and after the agent (output safety check). Layering reduces single points of failure.

**R25. What does an LLM gateway provide?**  
One interface to multiple providers, automatic fallbacks, cost tracking, caching, and routing/load balancing (e.g. least-busy, latency-based). Trade-off: an extra service to operate.

**R26. What are the steps of LangSmith evaluation?**  
Create a dataset of examples with inputs and reference outputs, run the application on each example, and score outputs with evaluators using `client.evaluate(...)`. Compare experiments on the same dataset to judge changes in model, prompt or retrieval.

**R27. Correctness vs relevance vs groundedness vs retrieval relevance?**  
Correctness compares the answer with a reference answer. Relevance checks whether the answer addresses the question (no reference needed). Groundedness checks whether the answer is supported by retrieved documents. Retrieval relevance checks whether retrieved documents relate to the question. Together they separate retrieval failures from generation failures.

**R28. Why put an `explanation` field before the verdict in an LLM-judge schema?**  
The judge generates its reasoning before the final grade, which encourages step-by-step assessment and often improves grading quality. LLM judges still need spot checks against human labels.

**R29. What does `@traceable` do?**  
It records a function's inputs, outputs and nested calls as a LangSmith trace, so you can inspect retrieved documents, prompts, latency and errors for each request.

🧪 **Practice:** Answer R1–R29 aloud, then draw CRAG and Adaptive RAG from memory.

---

## 19. RAG Bootcamp Spot the Bug Scenarios

Continues from [section 17](#17-langchain-spot-the-bug-scenarios-cross-repo) (S25–S38). Grounded in the bootcamp notebooks.

**S39. Adaptive RAG regeneration loop never ends.**  
*Bug:* The "not supported" branch goes from the answer check back to `generate` with no attempt counter.  
*Why it breaks:* If the model keeps producing ungrounded answers, the graph regenerates until LangGraph's recursion limit, wasting tokens and time.  
*Fix:* Track `attempts` in state, stop after a small limit, and return a fallback such as "I don't know" or escalate.

**S40. Reflection check misfires on free text.**  
*Bug:* `verified = "yes" in feedback` where `feedback` is the lowercased reflection.  
*Why it breaks:* Feedback like "the answer is not fully correct, yes there are gaps..." contains "yes" and is treated as verified.  
*Fix:* Use structured output (e.g. `verified: bool`) or check a strict prefix such as `feedback.startswith("yes")`.

**S41. Semantic cache searches an empty index.**  
*Bug:* Calling `QA_CACHE.similarity_search_with_score(q, k=3)` before anything has been cached.  
*Why it breaks:* Searching an empty FAISS index can fail.  
*Fix:* Check `QA_CACHE.index.ntotal == 0` and treat it as a miss, as the bootcamp notebook does.

**S42. Cache threshold direction reversed.**  
*Bug:* Treating a larger FAISS L2 distance as more similar, e.g. `if dist >= threshold: hit`.  
*Why it breaks:* With L2 distance, lower means more similar, so unrelated questions become hits and similar ones miss.  
*Fix:* Use `dist <= CACHE_DISTANCE_THRESHOLD`, and tune the threshold on real queries.

**S43. Stale cached answers after re-indexing.**  
*Bug:* Documents are updated, but the semantic answer cache keeps old answers with `CACHE_TTL_SEC = 0` (disabled).  
*Why it breaks:* Similar questions keep receiving outdated answers.  
*Fix:* Set a TTL, or clear/version the cache whenever the document store changes.

**S44. Exact-match cache misses reworded questions.**  
*Bug:* `Model_Cache.get(query)` keyed by the raw query string.  
*Why it breaks:* "give me 500 words on langgraph?" and "can you give me 500 words on langgraph?" are different keys.  
*Fix:* Normalize keys, or use a semantic cache with a tuned threshold.

**S45. Iterative retrieval loops back to the answer without new context.**  
*Bug:* In `6-Iterativeretrieval.ipynb`, `builder.add_edge("answer", END)` is added alongside the `answer → reflect` edge.  
*Why it breaks:* Depending on graph execution, the run can end right after the first answer, so reflection and refinement never improve it.  
*Fix:* Remove the direct `answer → END` edge and let the reflection step decide when to finish.

**S46. Self-reflection retries without changing the query.**  
*Bug:* When reflection says the answer is incomplete, the graph goes back to `retriever` with the same question.  
*Why it breaks:* The same query retrieves the same documents, so the next answer is likely the same.  
*Fix:* Add a query-refinement step before re-retrieval, as in the iterative retrieval notebook.

**S47. LangSmith evaluator reads the wrong output key.**  
*Bug:* A correctness evaluator reads `outputs["response"]` while the RAG app returns `{"answer": ..., "documents": ...}`.  
*Why it breaks:* The key is missing, raising `KeyError` or grading empty text.  
*Fix:* Match evaluator keys to the target function's return keys (`answer` for the RAG bot).

**S48. Groundedness evaluator cannot see retrieved documents.**  
*Bug:* The RAG function returns only `{"answer": ...}`, but groundedness needs the retrieved documents.  
*Why it breaks:* The evaluator cannot compare the answer with the context.  
*Fix:* Return `{"answer": ..., "documents": docs}` from the traced RAG function.

**S49. Credentials hardcoded in notebooks.**  
*Bug:* Database passwords or API keys written directly in notebook cells and committed.  
*Why it breaks:* Anyone with repo access can use them, and they remain in git history.  
*Fix:* Load from environment variables or a secret manager, remove the values, and rotate the exposed credentials.

**S50. Code-execution tool used without a sandbox.**  
*Bug:* A hierarchical agent team gives an agent `PythonREPL`, which runs code on the host.  
*Why it breaks:* Model-generated or injected code can read, modify or delete local data.  
*Fix:* Run code tools in a sandbox/container with limited permissions, or remove them.

**S51. CLIP text chunks too long.**  
*Bug:* Multimodal RAG embeds long text chunks with CLIP.  
*Why it breaks:* CLIP truncates text at 77 tokens, so the rest of each chunk is ignored in the embedding.  
*Fix:* Use short text chunks for CLIP embeddings, or embed text with a text embedding model and fuse results.

**S52. Multi-source synthesis loses attribution.**  
*Bug:* Retrieved content from internal docs, Wikipedia and arXiv is concatenated without labels.  
*Why it breaks:* The model cannot tell sources apart, so citations and conflict handling suffer.  
*Fix:* Label each section (e.g. `[Wikipedia]`) and ask for source attribution.

🧪 Pick three scenarios, reproduce them in a small script, and write root cause → fix.

---

---

**Practise under time pressure:** [Mock Interviews & Grading Rubrics](MOCK-INTERVIEWS-AND-RUBRICS.md)

**Back to:** [README](README.md) · [Must-Do Projects](MUST-DO-PROJECTS.md) · [Unified Learning Map](UNIFIED-LEARNING-MAP.md)

---

## 20. Latest GenAI Trends (December 2026): Reasoning, Architectures, Inference, Context & Post-Training

Answered questions on the latest-trends guides: [Reasoning Models & Modern Architectures](01-Foundations/REASONING-MODELS-AND-MODERN-ARCHITECTURES.md) · [Modern Inference & Serving](05-Advanced-Projects/MODERN-INFERENCE-AND-SERVING.md) · [Context Engineering & Modern Post-Training](02-LangChain-Basics/CONTEXT-ENGINEERING-AND-MODERN-POST-TRAINING.md) · offline checks in [starter-templates/07_verify_modern_genai_concepts.py](starter-templates/07_verify_modern_genai_concepts.py).

### Reasoning models & test-time compute

**T1. What is a reasoning model, and when would you not use one?**  
A model trained to generate intermediate reasoning tokens before its final answer. It is stronger on math, code, logic and multi-step planning, but uses more output tokens, latency and cost. For simple extraction, classification or formatting, a standard instruct model (or low reasoning effort / thinking off) is usually enough.

**T2. What is test-time compute (inference-time scaling)?**  
Spending more compute per query instead of only during training: longer chains of thought, sampling many answers (best-of-N, self-consistency), critique-and-revise loops, or search over reasoning steps. It trades latency and cost for accuracy on hard tasks.

**T3. With best-of-N and a perfect verifier, what is the probability of getting at least one correct answer?**  
If each independent sample is correct with probability $p$, then $1 - (1-p)^N$. Without a reliable verifier or selector, the practical gain is smaller; majority vote helps only when correct answers agree and wrong ones differ.

**T4. What is RLVR?**  
Reinforcement Learning with Verifiable Rewards: the reward comes from an automatic checker (answer match, unit tests, schema validation) instead of a learned preference model. Checkers are cheap and hard to game, so RLVR scales well for reasoning training.

**T5. How does GRPO differ from PPO?**  
GRPO removes PPO's separate critic/value model. For each prompt it samples a group of responses and computes each advantage relative to the group's rewards: $\hat{A}_i = (r_i - \operatorname{mean}(r)) / (\operatorname{std}(r) + \varepsilon)$. This saves memory and simplifies training.

**T6. What happens in GRPO if every response in a group gets the same reward?**  
All advantages are zero, so the prompt gives no learning signal. RLVR data therefore needs problems that are neither always solved nor always failed by the current model.

**T7. What is reasoning distillation?**  
Using reasoning traces from a large reasoning model as supervised fine-tuning data for smaller models (e.g. DeepSeek-R1 distilled Qwen/Llama models). Small distilled models can run locally or on free tiers, but may inherit verbose "overthinking".

### Modern architectures & efficiency

**T8. In a sparse Mixture-of-Experts model, what is the difference between total and active parameters?**  
Total parameters include all experts and determine memory needed to load the model. Active parameters are those used per token (routed experts plus shared parts) and drive most of the compute. Names like `30B-A3B` indicate ~30B total and ~3B active.

**T9. Why can an MoE model be fast but still need lots of memory?**  
Only a few experts run per token, so compute is low, but every expert must be stored, so memory depends on total parameters.

**T10. Compare MHA, GQA, MQA and MLA in terms of KV cache.**  
MHA stores separate K/V per query head (largest). GQA shares K/V across groups of query heads. MQA uses one K/V head. MLA stores a compressed latent vector (plus a small RoPE component) per token instead of full K and V, greatly reducing cache size.

**T11. Write the KV-cache memory formula.**  
$M_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot S \cdot B \cdot b$, where $L$ is layers, $n_{\text{kv}}$ KV heads, $S$ cached tokens, $B$ batch/concurrent sequences and $b$ bytes per element. The 2 counts keys and values.

**T12. What is a hybrid linear-attention / SSM model?**  
A model that mixes mostly linear-attention or state-space (recurrent, fixed-size state) layers with some full-attention layers. Linear/SSM layers make long contexts cheaper; the remaining full-attention layers preserve precise recall. Example: Qwen3-Next / Qwen3.5 combine Gated DeltaNet layers with full attention in about a 3:1 ratio.

**T13. What problem do RoPE scaling methods like YaRN solve?**  
Models using rotary position embeddings degrade beyond the context lengths seen in training. Position interpolation and YaRN rescale positions/frequencies (YaRN also adjusts attention temperature) so the model can handle longer contexts with limited further training.

**T14. Does a 1M-token context window mean you should put everything into the prompt?**  
No. Effective use of context can be weaker than the advertised length (e.g. "lost in the middle"), and long prompts raise prefill latency, cost and KV-cache memory. Retrieval and context engineering are often cheaper and more accurate.

**T15. Compare FP8, MXFP4/NVFP4 and INT4 quantization.**  
FP8 (8-bit floating point) is common for datacenter inference with near-BF16 quality. MXFP4 and NVFP4 are 4-bit floating-point formats with shared block scales (gpt-oss was released with MXFP4 MoE weights; NVFP4 targets newer NVIDIA GPUs). INT4 methods such as AWQ, GPTQ, bitsandbytes NF4 and GGUF Q4 are widely used for local and GPU serving.

**T16. What are Diffusion Transformers and rectified flow?**  
DiT replaces the U-Net backbone of diffusion models with a transformer over latent patches, which scales well. Rectified flow / flow matching trains approximately straight paths from noise to data, which can reduce the number of sampling steps. Many modern open image/video generators use these ideas.

**T17. What is a native multimodal or "omni" model?**  
A model trained jointly on multiple modalities (text, images, audio, sometimes video) rather than bolting on a separate encoder; omni models can also output speech. This enables unified document/screenshot/audio understanding and speech-to-speech agents.

### Modern inference & serving

**T18. What is continuous batching?**  
The scheduler adds new requests to the running batch as soon as other sequences finish, instead of waiting for a whole fixed batch. It improves GPU utilization and throughput.

**T19. What problem does PagedAttention solve?**  
KV-cache memory fragmentation. By storing the cache in fixed-size blocks allocated on demand (like OS paging), vLLM avoids reserving contiguous memory for each sequence's maximum length, allowing more concurrent sequences.

**T20. What is RadixAttention in SGLang?**  
A prefix-caching mechanism that stores cached KV prefixes in a radix tree and reuses the longest shared prefix across requests, which helps multi-turn chats, few-shot prompts and agent workloads with repeated prefixes.

**T21. Prefill vs decode: which is compute-bound and which is memory-bound?**  
Prefill processes the prompt in parallel and is mostly compute-bound (drives TTFT). Decode generates one token at a time and is mostly memory-bandwidth-bound (drives inter-token latency).

**T22. What is disaggregated prefill/decode serving?**  
Running prefill and decode on separate worker pools and transferring the KV cache between them, so each phase can be optimized and scaled independently. It adds transfer overhead and complexity, so it targets large deployments.

**T23. How does speculative decoding work, and does it change outputs?**  
A draft (small model, EAGLE head, MTP heads or n-grams) proposes $k$ tokens; the target model verifies them in one forward pass, accepts the matching prefix and adds one corrected/bonus token. With standard rejection sampling the output distribution matches the target model.

**T24. What is the expected tokens per step in speculative decoding?**  
With independent acceptance probability $\alpha$ and $k$ draft tokens: $(1 - \alpha^{k+1}) / (1 - \alpha)$. Higher acceptance and suitable $k$ give more tokens per target pass; gains shrink at high batch sizes.

**T25. How does a prompt prefix affect cost when prompt caching is available?**  
If a fraction $h$ of $T$ prompt tokens is cached and cached tokens cost a factor $d$ of the input price, input cost is $T(1-h)p_{\text{in}} + Th\,d\,p_{\text{in}}$. Put stable instructions, tools and documents first and the variable question last to maximize $h$.

**T26. JSON mode vs structured outputs vs grammar-guided decoding?**  
JSON mode guarantees syntactic JSON but not your schema. Structured outputs constrain decoding to a JSON Schema. Grammar-guided decoding uses a grammar or regex to mask illegal tokens at each step, supporting custom formats. None guarantee that the content is semantically correct.

**T27. Which serving engine would you choose?**  
Ollama for easy local use; llama.cpp for CPU/GGUF; vLLM for high-throughput GPU serving with broad support; SGLang for heavy prefix reuse and fast structured generation; Groq or Hugging Face Inference Providers when you have no GPU and want hosted open-weight models.

### Context engineering, protocols, post-training, evaluation & guardrails

**T28. Context engineering vs prompt engineering?**  
Prompt engineering is about wording a single instruction. Context engineering manages everything in the context window across calls — instructions, tools, retrieved docs, memory, history and tool results — selecting, compressing, ordering and isolating information.

**T29. Explain write, select, compress and isolate for agent context.**  
Write: store information outside the window (notes, memory). Select: bring in only relevant memories, documents or tools. Compress: summarize or trim old turns and tool outputs. Isolate: use separate contexts (e.g. sub-agents) that return short results.

**T30. MCP vs A2A?**  
MCP standardizes how an AI application connects to tools, data and prompts (agent ↔ tools). A2A standardizes communication between agents (agent ↔ agent), including discovery via agent cards and task exchange. They are complementary.

**T31. DPO vs RLHF?**  
RLHF trains a reward model from preferences and optimizes with RL. DPO directly optimizes the policy on (prompt, chosen, rejected) pairs with a classification-style loss relative to a reference model, avoiding a separate reward model and RL loop.

**T32. What is DoRA?**  
Weight-Decomposed Low-Rank Adaptation: it decomposes pre-trained weights into magnitude and direction and applies LoRA to the direction component, often getting closer to full fine-tuning quality than plain LoRA.

**T33. When should you use programmatic evaluation instead of LLM-as-a-judge?**  
Whenever outputs are checkable: exact answers, unit tests, schema validity. Use judges for open-ended quality, and calibrate them against human labels because of position, verbosity and self-preference biases.

**T34. How do you reduce LLM-as-a-judge bias?**  
Use clear rubrics, ask for reasoning before scores, randomize answer order in pairwise comparisons, compare against human labels, and use multiple judges or repeated runs when stakes are high.

**T35. What is indirect prompt injection and how do you defend against it?**  
Malicious instructions hidden in content the app reads (documents, web pages, emails, tool results). Defenses: treat external content as untrusted data with delimiters, input/output guards, least-privilege tools, argument validation, human approval for irreversible actions, and injection test cases in evaluation.

### Latest-trends Spot the Bug scenarios

**S53. MoE memory estimated from active parameters.**  
*Bug:* Planning GPU memory for a `30B-A3B` MoE as if it were a 3B dense model.  
*Why it breaks:* All experts must be loaded, so memory depends on the ~30B total parameters.  
*Fix:* Size weight memory from total parameters (and account for KV cache and overhead).

**S54. KV cache computed with query heads for a GQA model.**  
*Bug:* Using the number of query heads as $n_{\text{kv}}$ for a grouped-query model.  
*Why it breaks:* KV cache is overestimated by $n_q / n_{\text{kv}}$, leading to wrong capacity plans.  
*Fix:* Use the model's `num_key_value_heads`; for MLA use the latent dimensions.

**S55. Variable content placed before the shared prefix.**  
*Bug:* A RAG prompt puts the user question and timestamp before the long static instructions and documents.  
*Why it breaks:* Prefix caching cannot reuse anything after the first differing token, so every request recomputes the long prefix.  
*Fix:* Put static content first and variable content last.

**S56. GRPO advantages computed across different prompts.**  
*Bug:* Normalizing rewards over a batch of different prompts instead of within each prompt's group.  
*Why it breaks:* Easy prompts dominate; advantages no longer measure relative quality for the same prompt.  
*Fix:* Compute mean and standard deviation within the group sampled for each prompt.

**S57. Speculative decoding expected to speed up a saturated server.**  
*Bug:* Enabling speculative decoding on a server already running at very high batch sizes and expecting large gains.  
*Why it breaks:* The GPU is already compute-saturated, so verifying extra draft tokens costs real capacity.  
*Fix:* Use speculative decoding mainly for latency-sensitive, low-batch serving and benchmark both settings.

**S58. Trusting JSON mode to enforce a schema.**  
*Bug:* Using JSON mode and assuming fields and types match the application's schema.  
*Why it breaks:* JSON mode guarantees valid JSON syntax, not the required keys or types.  
*Fix:* Use JSON Schema structured outputs or validate with Pydantic and retry on failure.

**S59. Retrieved documents concatenated as instructions.**  
*Bug:* A RAG app inserts retrieved web text directly into the system prompt without labeling.  
*Why it breaks:* Injected instructions in a page can be followed as if they came from the developer.  
*Fix:* Delimit and label retrieved content as untrusted data, add guardrails, and restrict tool permissions.

**S60. Pairwise judge always shown the new model first.**  
*Bug:* In A/B evaluation the candidate answer is always presented as Answer A.  
*Why it breaks:* Position bias can systematically favour one side.  
*Fix:* Randomize or swap order and average results; calibrate against human labels.

**S61. Reasoning model used for bulk classification.**  
*Bug:* Sending millions of simple classification requests to a high-effort reasoning model.  
*Why it breaks:* Long reasoning traces add latency and output-token cost without improving easy labels.  
*Fix:* Use low reasoning effort or a small instruct model; reserve high-effort reasoning for hard cases.

🧪 Pick three scenarios, reproduce them in a small script, and write root cause → fix.

---

## 21. Review Fixes: LangChain 1.x LCEL, LangGraph Depth, MCP, Evaluation, pgvector, Crews and Deployment

Answered questions on the review-fix guides: [LangGraph Workflows §4–10](04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md#4-parallel-fan-out-and-reducers) · [MCP & A2A](04-Agents-and-LangGraph/MCP-AND-A2A.md) · [LangSmith & RAGAS Evaluation](03-RAG-Systems/LANGSMITH-AND-RAGAS-EVALUATION.md) · [pgvector](03-RAG-Systems/PGVECTOR-GUIDE.md) · [RAG Learning Path](03-RAG-Systems/RAG-LEARNING-PATH.md) · [CrewAI](05-Advanced-Projects/CREWAI-MULTI-AGENT.md) · [OpenAI Agents SDK](04-Agents-and-LangGraph/OPENAI-AGENTS-SDK.md) · [FastAPI Deployment](05-Advanced-Projects/FASTAPI-DEPLOYMENT-DOCKER.md).

### LangChain 1.x and LCEL retrieval chains

**V1. Why does `from langchain.chains import create_retrieval_chain` fail on LangChain 1.x?**  
In LangChain 1.x legacy chain APIs were moved out of `langchain` into the `langchain-classic` package, so the import raises `ModuleNotFoundError`. Either build the retrieval chain with LCEL, or install `langchain-classic` and import from `langchain_classic.chains` for legacy code.

**V2. How do you rebuild `create_retrieval_chain` with LCEL while keeping `answer` and `context`?**  
Use `RunnableParallel` to compute `context` (question → retriever) and pass through `input`, then `RunnablePassthrough.assign(answer=...)` where the answer branch formats the documents, applies the prompt, calls the LLM and parses with `StrOutputParser`. The output dict still has `input`, `context` and `answer`.

**V3. Why prefer partner packages over `langchain_community`?**  
`langchain_community` is being sunset and prints a deprecation warning. Integrations such as `langchain-chroma`, `langchain-groq`, `langchain-huggingface`, `langchain-qdrant` and `langchain-postgres` are maintained separately. Some utilities (e.g. `PyPDFLoader`, FAISS) may still only be in community or need their standalone package; check current docs.

**V4. How do you catch broken imports early?**  
Run an import smoke test in CI that imports every dependency used by the templates on the pinned versions, without API keys (see `starter-templates/smoke_test_imports.py`).

### LangGraph depth

**V5. Why do parallel branches need a reducer?**  
If two nodes in the same step write the same state key, LangGraph must know how to combine the values. A reducer such as `operator.add` on a list concatenates them; without a reducer, concurrent updates raise an error.

**V6. How do `interrupt()` and `Command(resume=...)` work?**  
`interrupt(payload)` pauses execution inside a node, saves state via the checkpointer and returns the payload to the caller. Resuming the same `thread_id` with `Command(resume=value)` continues, and `value` is returned by `interrupt()`. The node restarts from its beginning on resume, so keep side effects idempotent or after the interrupt.

**V7. When would you use a subgraph?**  
To reuse a self-contained workflow (e.g. retrieval or research) inside larger graphs, keep graphs modular, and isolate internal state. Shared keys map directly; otherwise wrap with input/output mapping.

**V8. What is `Send` and how does it enable map-reduce?**  
`Send(node, payload)` schedules a node with a custom input. A conditional edge can return a list of `Send`s, one per item, so workers run in parallel; a reducer merges their outputs before the reduce step.

**V9. `Command` vs conditional edges?**  
Conditional edges choose the next node from a routing function. `Command` lets the node itself both update state and choose where to go (`goto`), which is handy inside multi-agent handoffs.

**V10. Which checkpointer for which environment?**  
`InMemorySaver` for tests, `SqliteSaver` for local/single-process apps, `PostgresSaver` for production with multiple workers (call `setup()` once). All isolate conversations by `thread_id`.

**V11. Name LangGraph stream modes and one use each.**  
`updates` (per-node changes, progress), `values` (full state after each step), `messages` (LLM tokens for chat UIs), `custom` (node-emitted events), `debug`. Use `astream` in async servers.

### MCP and A2A

**V12. What are MCP tools, resources and prompts, and who controls each?**  
Tools are model-controlled actions; resources are application-controlled read-only data addressed by URI (templates add parameters); prompts are user-controlled templates.

**V13. stdio vs Streamable HTTP?**  
stdio runs a local server as a subprocess of the client; Streamable HTTP serves remote clients over HTTP and is where authorization (OAuth) applies.

**V14. How do you use MCP tools in LangChain?**  
`langchain-mcp-adapters` `MultiServerMCPClient` connects to one or more servers and `get_tools()` returns LangChain tools that can be passed to `create_agent`.

**V15. What MCP security risks matter?**  
Malicious tool descriptions or results (tool poisoning, indirect injection), over-privileged or unvetted servers, unauthenticated remote servers, and destructive actions without approval. Mitigate with review/pinning, least privilege, auth, validation and human approval.

**V16. What is an A2A Agent Card?**  
A JSON document describing a remote agent's identity, endpoint, skills and authentication requirements, typically served at `/.well-known/agent-card.json`, used for discovery.

**V17. MCP vs A2A in one sentence each?**  
MCP standardizes agent-to-tool/data connections; A2A standardizes agent-to-agent task exchange. They complement each other.

### LangSmith and RAGAS

**V18. Which environment variables enable LangSmith tracing?**  
`LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and optionally `LANGSMITH_PROJECT`. `LANGCHAIN_*` names are legacy aliases.

**V19. Offline vs online evaluation?**  
Offline evaluation scores your app on a fixed dataset/golden set before release to catch regressions. Online evaluation runs evaluators on sampled production traces and, with monitoring, tracks quality, latency, errors and cost after release.

**V20. Why pin prompt versions from the prompt hub?**  
Pulling `name:commit` ensures a later prompt edit doesn't silently change production behaviour; you can test new commits offline first.

**V21. Explain RAGAS faithfulness, answer relevancy, context precision and context recall.**  
Faithfulness: is the answer supported by retrieved context? Answer relevancy: does the answer address the question? Context precision: are relevant chunks ranked highly? Context recall: did retrieval find the information needed for the reference answer?

**V22. How do you use open-weight judges with RAGAS?**  
Point an OpenAI-compatible client at Groq (or use a local HF model) and pass it through RAGAS's LLM factory/wrapper, so evaluation doesn't depend on paid proprietary APIs.

### pgvector

**V23. Why use pgvector?**  
It adds vector similarity search to PostgreSQL, so embeddings, metadata and app data live in one transactional database with SQL filtering, joins, backups and access control.

**V24. HNSW vs IVFFlat?**  
HNSW builds slower and uses more memory but gives fast, high-recall queries (good default). IVFFlat builds faster with less memory but needs tuning and should be built after data is loaded.

**V25. Why did creating an HNSW index fail with "column does not have dimensions"?**  
The `embedding` column was created without a fixed dimension. Set `embedding_length` (e.g. 384) so the column is `vector(384)`, or alter the column type.

**V26. How do you do hybrid search in Postgres?**  
Run vector search (e.g. `embedding <=> query`) and full-text search over a `tsvector` column (GIN index), then fuse the ranked lists with Reciprocal Rank Fusion or weighted scores.

### CrewAI and OpenAI Agents SDK

**V27. CrewAI agent, task, crew and process?**  
An agent has a role, goal, backstory, LLM and tools. A task is work with description and expected output assigned to an agent. A crew groups agents and tasks. Process is `sequential` or `hierarchical` (manager delegates).

**V28. Crews vs Flows?**  
Crews coordinate role-based agents on tasks. Flows are event-driven orchestration (`@start`, `@listen`, `@router`) that connect steps, including multiple crews, with shared state.

**V29. How do you configure Groq in CrewAI?**  
Use the OpenAI-compatible endpoint: `LLM(model="openai/gpt-oss-20b", base_url="https://api.groq.com/openai/v1", api_key=...)`, or install `crewai[litellm]` and use `groq/...` model names.

**V30. What are the main building blocks of the OpenAI Agents SDK?**  
Agents (instructions, model, tools, handoffs, guardrails), Runner (executes the loop), function tools, handoffs to specialist agents, input/output guardrails, sessions for memory, and tracing.

**V31. How can the OpenAI Agents SDK run open-weight models on Groq?**  
Create an `AsyncOpenAI` client with Groq's base URL and pass it to `OpenAIChatCompletionsModel` as the agent's `model`. Disable default tracing if you don't want traces exported to OpenAI.

**V32. Handoffs vs agents-as-tools?**  
A handoff transfers control of the conversation to another agent. Agents-as-tools keep the main agent in control and call another agent like a tool, returning its result.

### Deployment

**V33. What should a Dockerfile for a FastAPI RAG API include?**  
Slim base image, dependency install before copying code (layer caching), model pre-download if using local embeddings, non-root user, exposed port, health check, and no secrets baked in.

**V34. Why use docker-compose for app + pgvector?**  
It defines both services, networking, environment, health checks and persistent volumes, so the API waits for a healthy database and data survives restarts.

**V35. Liveness vs readiness?**  
Liveness says the process is alive; readiness says it can serve traffic (e.g. database reachable). Orchestrators use them to restart or route traffic.

**V36. How do you handle long ingestion jobs in an API?**  
Accept the request, enqueue a background job/worker, return a job id, and let clients poll status or receive a callback.

### Review Spot the Bug scenarios

**V-S1. Legacy chain import on LangChain 1.x.**  
*Bug:* `from langchain.chains import create_retrieval_chain`. *Why it breaks:* module moved to `langchain-classic`. *Fix:* LCEL chain or `langchain_classic` import.

**V-S2. Interrupt without a checkpointer.**  
*Bug:* Compiling a graph that calls `interrupt()` without a checkpointer. *Why it breaks:* the paused state cannot be saved, so it cannot resume. *Fix:* compile with a checkpointer and resume with the same `thread_id`.

**V-S3. Resume on a new thread.**  
*Bug:* After an interrupt, the approval is sent with a different `thread_id`. *Why it breaks:* it starts a new run instead of resuming. *Fix:* reuse the original thread id.

**V-S4. pgvector index on dimensionless column.**  
*Bug:* Creating HNSW on `embedding vector` without dimensions. *Why it breaks:* pgvector requires fixed dimensions for these indexes. *Fix:* set `embedding_length`.

**V-S5. Old LangSmith env var only.**  
*Bug:* Setting only outdated variable names in new docs or mixed names across files. *Why it breaks:* confusion and inconsistent configuration. *Fix:* use `LANGSMITH_*` consistently.

**V-S6. Secrets in Docker image.**  
*Bug:* Copying `.env` into the image. *Why it breaks:* keys leak to anyone with the image. *Fix:* pass secrets at runtime via environment or secret manager; add `.env` to `.dockerignore`.

