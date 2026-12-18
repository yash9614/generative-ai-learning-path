# ❓ Important Interview & Practice Questions

A master question bank for this learning path, organised by stage. Sections 1–8 cover the core path and `full-stack-ai-with-python`; sections 9–12 add topics from `generative-ai-mastery/Materials`. Each answer is written to be said out loud in an interview: a crisp core answer, then trade-offs and practical gotchas.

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

**Back to:** [README](README.md) · [Must-Do Projects](MUST-DO-PROJECTS.md) · [Unified Learning Map](UNIFIED-LEARNING-MAP.md)
