# 02 - LangChain Basics

Master the core abstractions before building agents.

## Key Topics
- Chat models and prompts (OpenAI SDK vs LangChain wrappers)
- LCEL (LangChain Expression Language)
- Message history and stateful conversations
- Session management
- Message trimming
- Pydantic models for structured output

## Telusko Course Mapping
- `Calling Your First LLM` — raw OpenAI calls, system/human messages
- `Getting Started with LangChain 23-08-2026` and `Part-2`
- `Data Modeling with Pydantic` — structured output

Use `uv` for environments (preferred over plain venv in the course).

## New: Prompt Engineering Patterns
**[PROMPT-ENGINEERING-PATTERNS.md](PROMPT-ENGINEERING-PATTERNS.md)** — adapted from the `full-stack-ai-with-python/prompts` reference:
- Zero-shot, few-shot, chain-of-thought (step-by-step JSON loop), and persona prompting
- Structured JSON output (JSON mode, Pydantic structured outputs)
- Prompt formats / chat templates: Alpaca, ChatML, INST
- Gotchas found in reference examples (mislabelled examples, invalid JSON in prompts)

**Important questions:** [IMPORTANT-QUESTIONS.md → Prompt Engineering](../IMPORTANT-QUESTIONS.md#2-prompt-engineering--structured-outputs)

## New: LangChain Building Blocks & Memory Types
**[LANGCHAIN-BUILDING-BLOCKS-AND-MEMORY.md](LANGCHAIN-BUILDING-BLOCKS-AND-MEMORY.md)** — adapted from the `generative-ai-mastery/Materials` LangChain notebooks:
- LLMs vs chat models, temperature
- Prompt templates and chains (legacy `LLMChain` → LCEL)
- Sequential chains (`SimpleSequentialChain` vs `SequentialChain`) and LCEL equivalents
- Agents and tools overview
- Memory types: buffer, window, summary, trimming, external long-term memory; per-session history with `RunnableWithMessageHistory`

**Important questions:** [IMPORTANT-QUESTIONS.md → LangChain & Memory](../IMPORTANT-QUESTIONS.md#9-langchain-building-blocks-chains--memory-types)

## Must-Do Notebook
- [chatbots-with-memory.ipynb](chatbots-with-memory.ipynb) — Complete this first.

## What you should be able to do after this section
- Build a chatbot that remembers previous messages within a session.
- Use prompt templates correctly.
- Understand how to pass configuration (session_id) into a chain.
- Produce structured output with a Pydantic model.

**Next:** `03-RAG-Systems`.

**Related practice:** [Hosted vs local Hugging Face models in LangChain](../05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md#6-hosted-vs-local-hugging-face-models-in-langchain) · [Mock Interview Track A](../MOCK-INTERVIEWS-AND-RUBRICS.md#track-a--foundations--prompting-30-min)

## LangChain Cross-Repo: LangChain 1.0, Runnables, Loaders & Splitters

[LANGCHAIN-1-RUNNABLES-LOADERS-AND-SPLITTERS.md](LANGCHAIN-1-RUNNABLES-LOADERS-AND-SPLITTERS.md) — LangChain 1.0 package layout (including `langchain-classic` for legacy APIs), raw HTTP vs SDK vs LangChain chat models, messages and `usage_metadata`, `Document` and metadata, the Runnable interface (`invoke`/`batch`/`stream`/async), `RunnableLambda`, `RunnablePassthrough` and `RunnableParallel` in RAG chains, parsers vs structured output, streaming and image input, loaders (`load` vs `lazy_load`, JSON jq, `DirectoryLoader`), splitter choices and overlap, and Pydantic `args_schema`.

Sources: [sourangshupal/genai-langchain-tutorials](https://github.com/sourangshupal/genai-langchain-tutorials) (Sourangshu Pal, Krish Naik Academy), [telusko-aliens/agentic-ai-engineering-with-python](https://github.com/telusko-aliens/agentic-ai-engineering-with-python) (Telusko), and [yash9614/agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path). Interview questions: [IMPORTANT-QUESTIONS.md §16](../IMPORTANT-QUESTIONS.md#16-langchain-10-runnables-retrieval--agents-cross-repo).

## RAG Bootcamp: Guardrails, Gateway & Updated LangChain

The bootcamp's `langchain_updated/` notebooks (models, tools, messages, structured output, middleware) overlap the LangChain guides above. Its guardrails crash course and LiteLLM gateway tutorial are summarized in [LangGraph RAG Architectures & LangSmith Evaluation §10–11](../04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md#10-guardrails-with-langchain). Source: [yash9614/Ultimate-gar-Bootcamp-Using-angchain-angGraph-Lngsmith](https://github.com/yash9614/Ultimate-gar-Bootcamp-Using-angchain-angGraph-Lngsmith) (RAG bootcamp course dump).

## Latest GenAI Trends: Context Engineering, Protocols, Post-Training, Evaluation & Guardrails (December 2026)
**[CONTEXT-ENGINEERING-AND-MODERN-POST-TRAINING.md](CONTEXT-ENGINEERING-AND-MODERN-POST-TRAINING.md)** — context engineering vs prompt engineering and the write/select/compress/isolate strategies, MCP and A2A overview, modern post-training (SFT → DPO → RLVR/GRPO), LoRA/QLoRA/DoRA with a TRL example, verifiable evaluation and LLM-as-a-judge (open-weight judge on Groq), and layered guardrails against prompt injection.

**Important questions:** [Appendix: model-internals questions (was IMPORTANT-QUESTIONS.md §20)](../APPENDIX-MODEL-INTERNALS.md#context-engineering-protocols-post-training-evaluation--guardrails)
