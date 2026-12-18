# 🎤 Mock Interviews & Grading Rubrics

Three timed mock interview tracks built from this repo's materials. Run each track out loud (or with a friend / another assistant acting as interviewer), time yourself, then grade with the rubric.

| Track | Focus | Length | Best after |
|-------|-------|--------|------------|
| [Track A — Foundations & Prompting](#track-a--foundations--prompting-30-min) | Tokens, API parameters, prompting, LangChain basics | 30 min | Stages 01–02 |
| [Track B — RAG & Agents Systems Design](#track-b--rag--agents-systems-design-45-min) | RAG design, vector stores, LlamaIndex, queues, agents, app state | 45 min | Stages 03–05 |
| [Track C — Open Models & Fine-Tuning](#track-c--open-models--fine-tuning-30-min) | Local/quantized models, HF pipelines, QLoRA, classification | 30 min | Stage 06 |

Companion material: [Important Questions](IMPORTANT-QUESTIONS.md) · [Cheat Sheet](CHEATSHEET-AND-DECISION-MATRICES.md) · [Starter Templates](starter-templates/README.md) · [Architecture Diagrams](ARCHITECTURE-DIAGRAMS.md)

## How to run a mock interview

1. **Prepare:** keep a timer and a blank page. No notes during the round.
2. **Answer aloud** within the time box. Sketch diagrams for design questions.
3. **Expect probes:** after each answer, the interviewer asks the follow-up listed (or a variant).
4. **Grade** each question 0–3 with the rubric below, then read the "strong answer" notes.
5. **Review:** for any score ≤ 1, revisit the linked guide and redo that question 2–3 days later.

## Scoring rubric (per question)

| Score | Meaning |
|-------|---------|
| 0 | No answer, or fundamentally wrong |
| 1 | Names the concept but misses how it works or why it matters |
| 2 | Correct core explanation with a concrete example or trade-off |
| 3 | Correct, structured answer: mechanism + trade-offs + a practical gotcha or fix from real projects |

**Track result:** ≥ 80% of max = interview-ready · 60–79% = revise weak areas · < 60% = redo the stage.

---

## Track A — Foundations & Prompting (30 min)

Guides: [Tokenization & LLM APIs](01-Foundations/TOKENIZATION-AND-LLM-APIS.md) · [OpenAI API Parameters & Multimodal](01-Foundations/OPENAI-API-PARAMETERS-AND-MULTIMODAL.md) · [Prompt Engineering Patterns](02-LangChain-Basics/PROMPT-ENGINEERING-PATTERNS.md) · [LangChain Building Blocks & Memory](02-LangChain-Basics/LANGCHAIN-BUILDING-BLOCKS-AND-MEMORY.md)

| # | Time | Question | Strong answer includes | Weak answer looks like | Follow-up probe |
|---|------|----------|------------------------|------------------------|-----------------|
| A1 | 3 min | What is a token, and why do token counts matter? | Sub-word units; counts drive cost, context limits and latency; different tokenizers give different counts; non-English/code often uses more tokens | "Tokens are words" | How would you estimate the cost of processing a 50-page PDF? |
| A2 | 4 min | Explain `temperature`, `top_p` and `max_tokens`. When would you set temperature to 0? | Temperature controls randomness; top_p nucleus sampling; max_tokens caps output; temperature 0 (or near) for extraction, classification, factual Q&A, order-taking bots | Lists parameters without use cases | Why is `do_sample=True` with `temperature=0` in a local pipeline contradictory? |
| A3 | 4 min | What is the difference between system, user and assistant messages? | Roles structure the conversation; system sets behaviour/persona/rules; history is resent each call; assistant messages carry prior replies | "They're just labels" | Why does resending history increase cost over a long chat? |
| A4 | 4 min | Describe zero-shot, few-shot and chain-of-thought prompting with an example each. | Definitions + when each helps; few-shot shows format/style; CoT helps multi-step reasoning | Only definitions | How would you make the output reliably parseable? |
| A5 | 3 min | How do you call Gemini (or another provider) with the OpenAI SDK? | OpenAI-compatible endpoint: change `api_key`, `base_url`, model; compatibility is not total | Doesn't know provider switching | What breaks when switching providers? |
| A6 | 4 min | What is function/tool calling, and how does the loop work? | Model returns a tool name + arguments; your code executes; result returned as a tool message; model produces final answer | "The model runs code itself" | How do you stop an agent looping forever? |
| A7 | 4 min | Compare conversation buffer, window and summary memory. | Full history vs last k turns vs running summary; trade-offs in tokens, recall, extra LLM calls; modern per-session message history | Only names | How do you isolate memory per user in a web app? |
| A8 | 4 min | 🧪 Live: write a prompt template that summarises text in 3 bullets and returns JSON. | Clear role, constraints, output schema, delimiters around input; parse/validate JSON | Vague prompt, no format | How do you handle invalid JSON from the model? |

**Max score:** 24.

---

## Track B — RAG & Agents Systems Design (45 min)

Guides: [Production RAG](03-RAG-Systems/PRODUCTION-RAG-GUIDE.md) · [Vector Stores, LlamaIndex & RAG Apps](03-RAG-Systems/VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md) · [Vector DB & LlamaIndex Deep Dive](03-RAG-Systems/VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md) · [Qdrant RAG & Async Queue](03-RAG-Systems/QDRANT-RAG-AND-ASYNC-QUEUE.md) · [LangGraph Checkpointing](04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md) · [GenAI App Projects](05-Advanced-Projects/GENAI-APP-PROJECTS.md) · [Materials Project Deep Dive](05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md)

| # | Time | Question | Strong answer includes | Weak answer looks like | Follow-up probe |
|---|------|----------|------------------------|------------------------|-----------------|
| B1 | 5 min | Walk through a RAG pipeline end to end. | Ingestion (load, split, embed, store) separated from query (embed query, retrieve, prompt, generate); same embedding model both sides; citations | Only "put documents in a vector DB" | Why index offline and query online? |
| B2 | 4 min | How do chunk size and overlap affect quality? | Small chunks = precise retrieval, less context; large = more context, diluted similarity; overlap avoids cutting ideas; task-specific (question generation vs answering) | "Bigger is better" | Why does the Interview Question Creator use two chunk sizes? |
| B3 | 5 min | Compare Chroma, FAISS, Pinecone, Qdrant and Weaviate for a new project. | Local vs managed, persistence, filtering, scaling, hybrid search; decision criteria rather than a winner | Lists names only | How do you avoid duplicating vectors when re-running indexing in Chroma? |
| B4 | 4 min | Answers are irrelevant. How do you debug retrieval? | Inspect retrieved chunks and scores; check embedding model match, chunking, `k`, filters; try MMR/thresholds/hybrid/reranking; check prompt grounding | Blames the LLM immediately | What happens if you switch the embedding model without rebuilding the index? |
| B5 | 5 min | Design a financial news assistant that writes outlook and competitor reports (LlamaIndex project). | Offline indexing + persisted storage; metadata from filenames (ticker, date); filter boilerplate; metadata filters per ticker; synthesis across nodes; cite sources; disclaimer | Generic RAG answer | A user types `NVDA` but articles say "Nvidia" — what do you do? |
| B6 | 4 min | LlamaIndex vs LangChain: Documents, Nodes, query engine vs chat engine. | Documents → nodes with metadata; index; query engine for single questions, chat engine keeps history; `source_nodes` for citations; response modes | "They're the same" | What does `tree_summarize` do differently from stuffing? |
| B7 | 5 min | Design an API where users upload a PDF and get Q&A back, but processing takes minutes. | Validate upload (type, size, generated name); background job/queue; job id + status polling; per-job outputs; error states | Synchronous request that blocks | How do you prevent two users overwriting the same output CSV? |
| B8 | 4 min | Users report seeing other users' conversation in a Chainlit/Telegram bot. Why? | Shared module-level/global history; fix with per-session (`cl.user_session`) or per-`chat.id` state; persistent store for multi-process | Doesn't identify shared state | How would you scale this across multiple server processes? |
| B9 | 5 min | Explain LangGraph checkpointing and human-in-the-loop. | Graph of nodes/edges; state saved per `thread_id`; resume conversations; interrupts for approval | Confuses with chat history list | When do you need long-term memory (mem0) in addition? |
| B10 | 4 min | 🧪 Live design: multi-user document assistant for a company. Draw the architecture and justify choices. | Clear diagram: ingestion, store, retrieval, LLM, API, auth, per-user state, evaluation, monitoring; trade-offs | No diagram, no trade-offs | How would you evaluate answer quality before launch? |

**Max score:** 30.

---

## Track C — Open Models & Fine-Tuning (30 min)

Guides: [HF Pipeline Basics](06-Fine-tuning-HuggingFace/HF-PIPELINE-BASICS.md) · [Open Models, Local & Quantized](06-Fine-tuning-HuggingFace/OPEN-MODELS-LOCAL-AND-QUANTIZED.md) · [QLoRA & Classification](06-Fine-tuning-HuggingFace/FINE-TUNING-QLORA-AND-CLASSIFICATION.md) · [Materials Project Deep Dive §6](05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md#6-hosted-vs-local-hugging-face-models-in-langchain)

| # | Time | Question | Strong answer includes | Weak answer looks like | Follow-up probe |
|---|------|----------|------------------------|------------------------|-----------------|
| C1 | 3 min | When would you run an open model locally instead of calling a hosted API? | Privacy/data control, cost at scale, offline, customisation; vs quality, hardware, ops burden | "Local is always cheaper" | What hardware limits a 7B model? |
| C2 | 4 min | What is quantization, and what do 8-bit and 4-bit change? | Lower-precision weights → less memory; small quality loss; `bitsandbytes` / GGUF; enables consumer GPUs | "Compression" only | Why can quantized inference be slower on some hardware? |
| C3 | 4 min | Hosted Hugging Face inference vs local `transformers` pipeline in LangChain. | `HuggingFaceHub` vs `HuggingFacePipeline`; seq2seq `text2text-generation` vs decoder-only `text-generation`; token needed for gated models | Confuses the two | Why must Llama 2 Chat prompts use `[INST] ... [/INST]`? |
| C4 | 4 min | Prompting vs RAG vs fine-tuning — how do you choose? | Prompting for behaviour/format; RAG for changing/private knowledge; fine-tuning for style/format/task behaviour; combinations | Says fine-tuning adds knowledge reliably | Give an example where fine-tuning + RAG together make sense. |
| C5 | 5 min | Explain LoRA and QLoRA. | Freeze base weights; train small low-rank adapters; QLoRA = 4-bit NF4 base + adapters; `r`, `alpha`, dropout, `target_modules`; memory savings | "LoRA compresses the model" | What happens if you increase `r` a lot? |
| C6 | 4 min | Walk through the QLoRA training setup and key settings. | `BitsAndBytesConfig`; `use_cache=False`; tokenizer pad token; paged optimizer; gradient checkpointing; SFT trainer; save adapter | Recites library names only | Why set `padding_side="right"`? |
| C7 | 3 min | How do you use and evaluate a fine-tuned model? | Load adapter on base or merge into FP16 base; same chat template; compare base vs fine-tuned on held-out prompts | "Just load the adapter folder as a full model" | Why merge into an FP16 base rather than the 4-bit one? |
| C8 | 3 min | How does fine-tuned classification with logprobs work? | Train on labelled prompt/completion pairs; at inference compare label probabilities; `p = exp(logprob)`; check class balance | Doesn't mention probabilities | How would you evaluate beyond accuracy? |

**Max score:** 24.

---

## Score sheet

| Track | Questions | Max | Your score | Weak areas to revisit |
|-------|-----------|-----|------------|-----------------------|
| A — Foundations & Prompting | 8 | 24 | | |
| B — RAG & Agents Systems Design | 10 | 30 | | |
| C — Open Models & Fine-Tuning | 8 | 24 | | |

**Back to:** [README](README.md) · [Important Questions](IMPORTANT-QUESTIONS.md) · [Must-Do Projects](MUST-DO-PROJECTS.md)
