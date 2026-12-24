# 🧰 Starter Templates

Clean, modernized, commented Python starters adapted from the best projects in [generative-ai-mastery/Materials](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/generative-ai-mastery/Materials). They fix issues found in the reference code (shared global chat history, unsafe upload filenames, shared output files, legacy SDK calls) and read all keys from environment variables.

> These templates are syntax-checked (`py_compile`) but were **not** run against live APIs, GPUs or services. Library APIs change between versions — pin versions and check docs if an import or argument differs.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
cp starter-templates/.env.example .env
# edit .env and add your keys
```

`.env.example` contains **placeholder names only**. `.env` is git-ignored.

## Templates

| # | File | Adapted from | What it shows |
|---|------|--------------|---------------|
| 01 | [`01_rag_chroma_citations.py`](01_rag_chroma_citations.py) | `1.Chroma_DB_demo.ipynb`, `RAG-Demo/`, `RAG-gemini/` | LCEL retrieval chain, Chroma persistence (index once, reuse), empty-document filtering, metadata kept for citations, interactive Q&A with sources |
| 02 | [`02_fastapi_pdf_qa_csv.py`](02_fastapi_pdf_qa_csv.py) | `Interview Question Creator/` | Safe PDF upload (UUID names, type/size/magic-byte checks), background jobs with status polling, per-job CSV output, JSON question lists, two chunk sizes, FAISS answering |
| 03 | [`03_chainlit_session_chatbot.py`](03_chainlit_session_chatbot.py) | `LLM-Apps-with-Chainlit-main/` | OrderBot system prompt, `@cl.on_chat_start`, `cl.user_session` per-session history, async client, history trimming |
| 04 | [`04_telegram_bot_per_chat.py`](04_telegram_bot_per_chat.py) | `OpenAI/Telegram-chatbot/` | aiogram 3.x router, `/start` `/help` `/clear`, per-`chat.id` history with trimming, error handling |
| 05 | [`05_llamaindex_persisted_query_engine.py`](05_llamaindex_persisted_query_engine.py) | `LlamaIndex_demo.ipynb`, `financial-stock-llama-index_/` | `Settings`, persisted index reused across runs, query engine, printed `source_nodes` with scores, ticker/date metadata parsed from financial-news filenames + metadata filter |
| 06 | [`06_qlora_finetune_template.py`](06_qlora_finetune_template.py) | `Llama2 fine-tuning/` | Config-driven QLoRA: 4-bit NF4 loading, `LoraConfig` with target modules, training arguments, adapter saving, optional merge into FP16 base, smoke test with chat template |

## Suggested order
1. Start with **01** to see the full RAG loop.
2. Move to **05** to compare LlamaIndex with LangChain.
3. Build **02**, **03**, **04** to practise serving and state isolation.
4. Run **06** on a GPU (e.g. Colab) when you reach fine-tuning.

## Requirements by template

```bash
# 01
pip install langchain langchain-openai langchain-chroma langchain-community pypdf python-dotenv
# 02
pip install fastapi uvicorn python-multipart langchain langchain-openai langchain-community langchain-text-splitters faiss-cpu pypdf python-dotenv
# 03
pip install chainlit openai python-dotenv
# 04
pip install aiogram openai python-dotenv
# 05
pip install llama-index llama-index-llms-openai llama-index-embeddings-openai python-dotenv
# 06 (GPU)
pip install torch transformers datasets accelerate peft trl bitsandbytes tensorboard
```

## Safety checklist for these templates
- Keys only via `.env` / environment variables.
- Upload names generated server-side; only PDFs accepted.
- Conversation state isolated per session / chat.
- Outputs per job, not shared filenames.

**Back to:** [Main README](../README.md) · [Architecture Diagrams](../ARCHITECTURE-DIAGRAMS.md) · [Mock Interviews](../MOCK-INTERVIEWS-AND-RUBRICS.md)

## Latest GenAI Trends (December 2026)
| # | Template | What it demonstrates |
|---|----------|----------------------|
| 07 | [`07_verify_modern_genai_concepts.py`](07_verify_modern_genai_concepts.py) | 100% offline, standard-library checks (no API keys): KV-cache sizing and GQA/MLA savings, GRPO group-relative advantages, speculative decoding expected tokens per step, prompt-cache cost math, MoE active-vs-total ratio and weight memory, best-of-N probability, LoRA parameter count |

```bash
python starter-templates/07_verify_modern_genai_concepts.py
```

## Review Additions
| File | What it demonstrates |
|------|----------------------|
| [smoke_test_imports.py](smoke_test_imports.py) | Imports every starter's dependencies (and loads each starter module) without API keys; confirms legacy `langchain.chains` imports fail on LangChain 1.x and work from `langchain-classic` |
| [mcp_learning_server.py](mcp_learning_server.py) · [mcp_learning_client.py](mcp_learning_client.py) | MCP tools, resource, resource template and prompt with the official `mcp` SDK over stdio |

Starters 01 and 02 now build the retrieval chain with LCEL (`RunnableParallel` + `RunnablePassthrough.assign`) so they work on LangChain 1.x; starter 01 defaults to Groq + local Hugging Face embeddings (`--provider openai` for OpenAI).

```bash
python starter-templates/smoke_test_imports.py
python starter-templates/mcp_learning_client.py
```
