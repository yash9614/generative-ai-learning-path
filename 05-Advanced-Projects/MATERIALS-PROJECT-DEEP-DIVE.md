# 🔎 Materials Project Deep Dive: Financial News, Gemini RAG, Uploads, Refine Chains & Local HF Pipelines

> Remaining hands-on details from [generative-ai-mastery/Materials](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/generative-ai-mastery/Materials) that earlier guides only summarised. Earlier coverage: [Vector stores, LlamaIndex & RAG apps](../03-RAG-Systems/VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md), [Vector DB & LlamaIndex deep dive](../03-RAG-Systems/VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md), [GenAI App Projects](GENAI-APP-PROJECTS.md).

## Safe by default

For optional project 22: apply these checks when extending the guide.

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

| # | Topic | Reference |
|---|-------|-----------|
| 1 | [Financial news analysis with LlamaIndex: files, metadata, noise, synthesis](#1-financial-news-analysis-with-llamaindex) | `financial-stock-llama-index_/` |
| 2 | [RAG-Demo (OpenAI) vs RAG-gemini: what actually changes](#2-rag-demo-openai-vs-rag-gemini) | `RAG-Demo/`, `RAG-gemini/` |
| 3 | [Flask upload, MIME and temp-file patterns (Whisper / DALL·E demos)](#3-flask-upload-mime-and-temp-file-patterns) | `OpenAI/Audio-transilation/`, `OpenAI/DALLE-demo/` |
| 4 | [Interview Question Creator: refine prompts and token budgeting](#4-interview-question-creator-refine-prompts-and-token-budgeting) | `Interview Question Creator/` |
| 5 | [Telegram bot: command and state lifecycle](#5-telegram-bot-command-and-state-lifecycle) | `OpenAI/Telegram-chatbot/` |
| 6 | [Hosted vs local Hugging Face models in LangChain](#6-hosted-vs-local-hugging-face-models-in-langchain) | `LangChain_with_Hugging_Face.ipynb`, `open llm/Code/Llama_2_LangChain.ipynb` |

---

## 1. Financial News Analysis with LlamaIndex

The project is a four-step pipeline: `01_fetch_data.py` downloads and unzips `articles.zip`; `02_index_news.py` loads the folder with `SimpleDirectoryReader('articles')`, builds a vector index and calls `storage_context.persist()`; `03_query_news.py` reloads `./storage` and queries; `app.py` is a Streamlit UI with two report types.

### What the article files contain

- Filenames follow `YYYY-MM-DD-TICKER-<id>.html`, e.g. `2023-04-03-NVDA-BZ$141cfc5c.html`. The **date and ticker are in the filename**, not necessarily in clean metadata.
- The corpus has 570 HTML files: 100 each for AAPL, GOOG, META, MSFT and NVDA, and 70 for TSM.
- **Many files are boilerplate** (lists of related tickers and "Copyright © Benzinga…" footers) with little real news. A few are genuine articles of a few thousand characters. Indexing everything adds noise that can fill top-k results.

### Practical improvements

```python
import re
from pathlib import Path
from llama_index.core import SimpleDirectoryReader

NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})-([A-Z]+)-")

def file_metadata(path: str) -> dict:
    m = NAME.match(Path(path).name)
    return {"date": m.group(1), "ticker": m.group(2)} if m else {}

docs = SimpleDirectoryReader("articles", file_metadata=file_metadata).load_data()
docs = [d for d in docs if len(d.text.strip()) > 200]   # drop boilerplate-only pages
```

Then restrict retrieval with a metadata filter, so a report on NVDA is grounded in NVDA articles:

```python
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters

filters = MetadataFilters(filters=[MetadataFilter(key="ticker", value="NVDA")])
engine = index.as_query_engine(filters=filters, similarity_top_k=8)
```

See [`starter-templates/05_llamaindex_persisted_query_engine.py`](../starter-templates/05_llamaindex_persisted_query_engine.py).

### Report prompts and synthesis

The Streamlit app builds prompts from the user's input:

- **Single Stock Outlook:** `"Write a report on the outlook for {symbol} stock from the years 2023-2027. Be sure to include potential risks and headwinds."`
- **Competitor Analysis:** `"Write a report on the competition between {symbol1} stock and {symbol2} stock."`

Things to know:

- **Ticker vs company name.** Users type `NVDA`, but articles mostly say "Nvidia". Retrieval on the bare ticker can miss relevant chunks; expand the query (`NVDA OR Nvidia`) or rely on the ticker metadata filter.
- **Comparison queries.** One similarity search for "competition between A and B" may return chunks about only one company. Retrieve per company (filtered) and combine, or use a sub-question approach.
- **Long reports.** A report needs several pieces of evidence. Raise `similarity_top_k`, and choose a response mode that synthesises across nodes (e.g. `tree_summarize`) rather than stuffing a few chunks. See [response modes](../03-RAG-Systems/VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md#response-modes-how-retrieved-nodes-become-an-answer).
- **Stale forecasts.** The prompt asks for 2023–2027 outlooks from 2023 news. Ask the model to separate facts in the sources from speculation, and to cite article dates.
- **Streamlit reruns.** The app loads the index at import time; wrap it in `@st.cache_resource` so it loads once.
- **Version drift.** The reference uses legacy `llama_index` imports (`GPTVectorStoreIndex`, `ServiceContext`, `LLMPredictor`). Current code uses `llama_index.core` and `Settings`.
- **Unused requirements.** `requirements.txt` lists `ib_insync` and `pandas`, which none of the scripts import — check requirements against actual imports.

---

## 2. RAG-Demo (OpenAI) vs RAG-gemini

Both apps share the same LCEL skeleton: loader → `RecursiveCharacterTextSplitter(chunk_size=1000)` → Chroma → retriever → `create_stuff_documents_chain` + `create_retrieval_chain` → Streamlit `st.chat_input`.

| Aspect | `RAG-Demo` | `RAG-gemini` |
|--------|-----------|--------------|
| Source | `UnstructuredURLLoader` over 3 web pages | `PyPDFLoader("my_paper.pdf")` |
| Embeddings | `OpenAIEmbeddings()` (default model) | `GoogleGenerativeAIEmbeddings(model="models/embedding-001")` |
| LLM | `OpenAI(temperature=0.4, max_tokens=500)` — a **completion** model | `ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0)` — a **chat** model |
| Retriever `k` | 6 | 10 |
| Env key | `OPENAI_API_KEY` | `GOOGLE_API_KEY` |
| Package | `langchain-openai` | `langchain-google-genai` |

Historical note: the table shows the models used by the original reference apps. Google has since shut down `gemini-1.5-pro` and `embedding-001`; for a new version use `gemini-3.5-flash-lite` (without `temperature`) and `gemini-embedding-2`, and rebuild the vector store.

Lessons:

- **Provider swap is mostly embeddings + LLM + key.** Keep the chain, prompt and vector store the same.
- **Never mix embedding models.** A Chroma collection built with OpenAI embeddings cannot be queried with Gemini embeddings (different vector spaces and usually different dimensions). Rebuild the collection, or use a separate collection per embedding model.
- **Completion vs chat model.** Legacy completion models return plain text continuations; chat models follow system/human roles better. Prefer chat models for RAG.
- **`k` trades recall for noise and tokens.** Ten PDF chunks may exceed the prompt's useful context or bury the answer; tune `k` on real questions.
- **Both rebuild the index on every Streamlit rerun** and have no persistence. Cache with `@st.cache_resource` and persist Chroma (see [starter 01](../starter-templates/01_rag_chroma_citations.py)).
- **Neither shows sources.** Return `response["context"]` and display source/page metadata.

---

## 3. Flask Upload, MIME and Temp-File Patterns

The Whisper demo (`Audio-transilation/app.py`) accepts a form upload plus a target `language`:

```python
file = request.files["file"]
filename = file.filename
file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))   # client-controlled name
audio_file = open("static/Recording.mp3", "rb")                   # ignores the uploaded file!
```

Bugs and risks:

1. **Wrong file transcribed.** It saves the upload under its own name but always opens the hardcoded `static/Recording.mp3` (the same file `demo.py` uses). The transcript does not depend on what the user uploaded.
2. **Client-controlled filename.** Saving with `file.filename` allows overwriting or path traversal; use `secure_filename` or a generated name.
3. **No validation.** No extension/MIME/size checks, no `MAX_CONTENT_LENGTH`.
4. **Files never deleted or closed.** Uploads accumulate in `static/`, which Flask also serves publicly.
5. **Legacy SDK and debug mode.** `openai.Audio.translate` is the 0.x API; `debug=True` on `0.0.0.0` is unsafe.

A safer pattern:

```python
import os, uuid
from pathlib import Path
from flask import Flask, request, jsonify
from openai import OpenAI

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024   # reject oversized uploads
client = OpenAI()                                    # reads OPENAI_API_KEY
ALLOWED = {".mp3", ".wav", ".m4a", ".mp4", ".webm"}
UPLOADS = Path("uploads")

@app.post("/translate")
def translate():
    file = request.files.get("file")
    language = request.form.get("language", "French")
    if not file or Path(file.filename or "").suffix.lower() not in ALLOWED:
        return jsonify(error="Upload an audio file"), 400
    UPLOADS.mkdir(exist_ok=True)
    path = UPLOADS / f"{uuid.uuid4().hex}{Path(file.filename).suffix.lower()}"
    file.save(path)
    try:
        with open(path, "rb") as audio:
            transcript = client.audio.transcriptions.create(model="gpt-transcribe", file=audio).text
        reply = client.chat.completions.create(
            model=OPENAI_MODEL, temperature=0,
            messages=[{"role": "system", "content": f"Translate into {language}."},
                      {"role": "user", "content": transcript}], reasoning_effort="none",
        )
        return jsonify(text=reply.choices[0].message.content)
    finally:
        path.unlink(missing_ok=True)                 # clean up temp file
```

Notes: extensions are a weak check — also inspect content type and, where possible, probe the file. Keep uploads outside `static/`. For DALL·E-style demos, send prompts in a POST body rather than the URL path, and validate prompt length.

---

## 4. Interview Question Creator: Refine Prompts and Token Budgeting

The reference generates questions with `load_summarize_chain(..., chain_type="refine")` and two prompts (`src/prompt.py`).

**Initial prompt** — role ("expert at creating questions"), audience (coders preparing for tests), the chunk between `------------` delimiters, and the instruction "Make sure not to lose any important information."

**Refine prompt** — receives `{existing_answer}` (questions so far) and `{text}` (next chunk), and says: refine the existing questions or add new ones "(only if necessary)"; "If the context is not helpful, please provide the original questions."

Design lessons:

- **The refine prompt must preserve earlier output.** Without "provide the original questions", later chunks can erase earlier questions.
- **Running output grows.** Each refine call sends the existing questions plus a new chunk, so later calls use more tokens. Cap the number of questions in the prompt (e.g. "keep at most 20 questions").
- **Cost is linear and sequential.** With 10,000-token question chunks, an N-token document needs about N/10,000 sequential calls; map-reduce can run in parallel.
- **Chunk sizes are task-specific.** Large chunks (10,000 tokens) give question generation broad context; small chunks (1,000 tokens) give answering precise retrieval.
- **`TokenTextSplitter` counts tokens**, matching model limits; character splitters only approximate.
- **Output parsing.** Questions are split on newlines and kept if they end in `?` or `.`. Numbered lines, headings and "QUESTIONS:" labels leak through. Ask for a JSON array and parse it ([starter 02](../starter-templates/02_fastapi_pdf_qa_csv.py)).
- **Pages are concatenated** before splitting, so page metadata is lost — keep per-page documents if you want citations.

Modern refine equivalent in LCEL (conceptual):

```python
questions = initial_chain.invoke({"text": chunks[0]})
for chunk in chunks[1:]:
    questions = refine_chain.invoke({"existing_answer": questions, "text": chunk})
```

---

## 5. Telegram Bot: Command and State Lifecycle

```mermaid
sequenceDiagram
  participant U as User (Telegram)
  participant T as Telegram servers
  participant B as Bot process (polling)
  participant L as LLM
  U->>T: /start, /help, /clear or text
  T-->>B: getUpdates (long polling)
  B->>B: Dispatcher picks handler by command filter
  alt /clear
    B->>B: reset history for this chat.id
  else text
    B->>L: system + history[chat.id] + text
    L-->>B: reply
    B->>B: append reply to history[chat.id]
  end
  B->>T: sendMessage(chat_id)
  T-->>U: reply
```

Reference behaviour (`main.py`, aiogram 2.x):

- `/start`, `/help`, `/clear` are command handlers; a catch-all handler processes everything else.
- A single global `Reference.response` stores **only the last assistant reply** and is shared by **all chats**. Consequences: user turns are never remembered, and one user's conversation leaks into another's.
- `openai.api_key` uses the legacy SDK, and the env var is spelled `OpenAI_API_KEY` (env names are case-sensitive on Linux).
- `executor.start_polling(dispatcher, skip_updates=False)` is aiogram 2.x; 3.x uses `Router` and `await dp.start_polling(bot)`.
- The echo bot in `research/` shows the minimal handler structure before adding the LLM.

Fix: keep `history_by_chat[chat.id]` with both roles, trim to the last N turns, and reset only that chat on `/clear`. See [`starter-templates/04_telegram_bot_per_chat.py`](../starter-templates/04_telegram_bot_per_chat.py).

---

## 6. Hosted vs Local Hugging Face Models in LangChain

`LangChain_with_Hugging_Face.ipynb` shows two ways to use open models:

| Approach | Wrapper | Where the model runs | Notes |
|----------|---------|----------------------|-------|
| Hosted API | `HuggingFaceHub(repo_id=..., model_kwargs={...})` | Hugging Face servers | Needs `HUGGINGFACEHUB_API_TOKEN`; no GPU locally |
| Local pipeline | `HuggingFacePipeline(pipeline=...)` | Your machine/GPU | Needs `transformers`, `accelerate`, optionally `bitsandbytes` |

Task selection matters:

- **Seq2seq (encoder-decoder)** models like `google/flan-t5-large` use `AutoModelForSeq2SeqLM` and the `"text2text-generation"` pipeline.
- **Decoder-only** models like Falcon-7B or Llama 2 use `AutoModelForCausalLM` and the `"text-generation"` pipeline.

Local Llama 2 (`Llama_2_LangChain.ipynb`) builds the pipeline with `torch_dtype=torch.bfloat16`, `device_map="auto"`, `max_length=1000`, `do_sample=True`, `top_k=10`. Gotchas:

- **`max_length` counts prompt + output**; prefer `max_new_tokens` to bound only the generated text.
- **`do_sample=True` with `temperature=0`** is contradictory: temperature 0 implies greedy decoding. Set `do_sample=False` for deterministic output.
- **Chat models need their chat template.** Raw prompts to Llama 2 Chat skip `[INST] ... [/INST]` formatting, which hurts quality.
- **Gated models** need `huggingface-cli login` and accepted licence terms.
- Legacy imports (`from langchain.llms import ...`, `LLMChain`) map to `langchain_huggingface` / `langchain_community` and LCEL (`prompt | llm`).

---

**Back to:** [Stage README](README.md) · [Starter Templates](../starter-templates/README.md) · [Architecture Diagrams](../ARCHITECTURE-DIAGRAMS.md) · [Mock Interviews](../MOCK-INTERVIEWS-AND-RUBRICS.md)
