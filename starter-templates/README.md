# 🧰 Starter Templates

## Safe by default

For optional project 21: apply these checks when extending the guide.

Reject client filenames that contain path components. Save uploads under a unique server-generated name, verify that the resolved path stays inside the upload directory, and enforce a size limit and an allowlist of extensions, content types and file signatures. Delete temporary files when the job finishes. The example below accepts PDFs; for text or audio, change the allowlist and check the matching signature or encoding.

```python
from pathlib import Path, PurePosixPath
from uuid import uuid4

ALLOWED = {".pdf": "application/pdf"}  # extend for other document types
MAX_BYTES = 5_000_000

def save_pdf(root: Path, filename: str, content_type: str, stream) -> Path:
    if not filename or any(c in filename for c in ("/", chr(92), chr(0))):
        raise ValueError("Invalid filename")
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix not in ALLOWED or content_type != ALLOWED[suffix]:
        raise ValueError("File type is not allowed")
    data = stream.read(MAX_BYTES + 1)
    if not data or len(data) > MAX_BYTES:
        raise ValueError("File is empty or too large")
    if not data.startswith(b"%PDF-"):
        raise ValueError("File content is not a PDF")
    base = root.resolve()
    target = (base / f"{uuid4().hex}{suffix}").resolve()
    if target.parent != base:
        raise ValueError("Upload path escapes the upload directory")
    with target.open("xb") as handle:
        handle.write(data)
    return target
```

Keep history in an object owned by the application, keyed by user and session, rather than in a module-level list. Limit history length, delete sessions when they end, and derive the user id from authentication before exposing the service to multiple users.

```python
class SessionStore:
    """Create one store per application and pass it where needed."""

    def __init__(self, max_messages: int = 10):
        self.sessions = {}
        self.max_messages = max_messages

    def add(self, user_id: str, session_id: str, message: str) -> list[str]:
        # user_id must come from the authenticated user.
        history = self.sessions.setdefault((user_id, session_id), [])
        history.append(message)
        del history[:-self.max_messages]
        return list(history)
```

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

## Bootcamp-Inspired Starters (08–14)

Original starters inspired by Sunny Savita's [Full-Stack GenAI Bootcamp](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0). The bootcamp has no license, so its folders are linked for reference and none of its notebooks, datasets or files are copied here. Each starter has an offline `--self-test` that needs no API key and no GPU.

| # | File | Inspired by | What it shows | Offline check |
|---|------|-------------|---------------|---------------|
| 08 | [`08_tiny_transformer_from_scratch.py`](08_tiny_transformer_from_scratch.py) | [Assignment-02](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Assignment-02-Understand-the-Transformer-code-from%20scratch) | CPU encoder-decoder Transformer: positional encoding, multi-head attention, padding and causal masks, training and greedy decoding | `uv run --extra finetune python starter-templates/08_tiny_transformer_from_scratch.py --self-test` |
| 09 | [`09_memory_augmented_rag.py`](09_memory_augmented_rag.py) | [Assignment-06](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Assignment-06-memory_augmented_rag_assignment) | Short-term, long-term and semantic memory in SQLite, citations, per-user isolation and deletion; Groq `openai/gpt-oss-20b` and local embeddings unless `--offline` | `uv run --extra core --extra rag python starter-templates/09_memory_augmented_rag.py --self-test` |
| 10 | [`10_staged_finetuning_cpt_sft_dpo.py`](10_staged_finetuning_cpt_sft_dpo.py) | [Class 23](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-23-13-Jun-2026-Preference-Alignment), [Class 24](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-24-14-Jun-2026-Finetuning-with-unsloth) | Continued pre-training, instruction SFT and DPO with current TRL 1.x trainers and LoRA | `uv run --extra finetune python starter-templates/10_staged_finetuning_cpt_sft_dpo.py --self-test` |
| 11 | [`11_deepeval_rag_and_agent_eval.py`](11_deepeval_rag_and_agent_eval.py) | [Class 58](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-58-14-Nov-2026-Evaluation), [Class 59](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-59-15-Nov-2026-Evaluation-part-2-deepeval) | Five DeepEval RAG metrics and tool correctness, with an offline judge or a Groq judge | `uv run --with "deepeval==4.3.7" python starter-templates/11_deepeval_rag_and_agent_eval.py --self-test` |
| 12 | [`12_pdf_parsing_for_rag.py`](12_pdf_parsing_for_rag.py) | [Class 30](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-30-Data-Parsing-for-RAG), [Class 32](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-32-18-July-2026-Data-Parsing-Extended) | PDF text, tables and images with page and content-type metadata; OCR only when a page has no text; optional Docling | `uv run --extra parsing python starter-templates/12_pdf_parsing_for_rag.py --self-test` |
| 13 | [`13_guardrails_offline_checks.py`](13_guardrails_offline_checks.py) | [Class 56](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-56-31-Oct-2026-Guradrails-and-Security-Part-1) | Schema validation, PII redaction, injection checks, tenant filters and tool authorization, without an LLM | `uv run python starter-templates/13_guardrails_offline_checks.py --self-test` |
| 14 | [`14_multimodal_qdrant_rag.py`](14_multimodal_qdrant_rag.py) | [Class 39](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-39-16-Aug-2026-MM-RAG-Project-Final), [Assignment-05](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Assignment-05-RAG-MMRAG) | Local Qdrant collection for text, tables and image captions, `query_points`, tenant filters, replacement on re-ingestion | `uv run --extra multimodal python starter-templates/14_multimodal_qdrant_rag.py --self-test` |

DeepEval is not a project extra. DeepEval 4.3.7 requires `click<8.4`, which conflicts with the fine-tuning stack on Windows and Python 3.13, so install it for one command with `--with`. Docling is optional and not pinned here because it pulls in a large dependency set; install it separately if you want `--docling`.

Pytest example for starter 11 (needs DeepEval and pytest for that command only):

```bash
uv run --with "deepeval==4.3.7" --with pytest pytest starter-templates/test_deepeval_offline.py
```

## Expected outputs

These are shortened offline outputs from this repository. Live model answers differ. Commands that need a key are not shown.

**01** prints usage with `--help`. A real run needs documents and a provider key.

```text
usage: 01_rag_chroma_citations.py [-h] [--provider {groq,openai}] [--reindex] [--k K] folder
```

**07**

```text
22/22 checks passed
```

**08 --self-test**

```text
[PASS] training loss decreases - 2.713 -> 0.624
[PASS] held-out exact-match accuracy >= 0.75 - accuracy 0.88
ALL OFFLINE TESTS PASSED
```

**09 --self-test**

```text
[PASS] RAG answers from the knowledge base with a citation - The probation period is six months. [handbook.md#probation]
ALL OFFLINE TESTS PASSED
```

**10 --self-test**

```text
[PASS] cpt stage finished with a finite loss - loss 4.1366
[PASS] sft stage finished with a finite loss - loss 4.5307
[PASS] dpo stage finished with a finite loss - loss 0.6931
ALL OFFLINE TESTS PASSED
```

**11 --self-test** ends with `ALL OFFLINE TESTS PASSED`.

**12 --self-test**

```text
[PASS] table is extracted as Markdown - | Item | Limit | / | --- | --- | / | Travel claim | 30 days | / | Home office | 500 dollars |
ALL OFFLINE TESTS PASSED
```

**13 --self-test**

```text
[PASS] PII is redacted - Contact [REDACTED_EMAIL] or [REDACTED_PHONE]. Card [REDACTED_CARD].
ALL OFFLINE TESTS PASSED
```

**14 --self-test**

```text
[PASS] tenant filter blocks another tenant's content
ALL OFFLINE TESTS PASSED
```

**MCP client**

```text
tools: ['search_notes', 'add_note']
search_notes: ['pgvector']
```

**Smoke test**

```text
171 passed, 6 skipped, 0 failed
```

Skipped imports are optional packages that are not installed, such as DeepEval. The passed and skipped counts change with the extras you installed.

Starters 02–06 are services, bots or GPU training jobs, so they have no single offline transcript. Use `--help` where the script supports it.
