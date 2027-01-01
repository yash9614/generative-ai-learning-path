# GenAI App Projects: Interview Question Creator, Chainlit OrderBot, Telegram Bot & UI Options

> Source inspiration: `generative-ai-mastery/Materials/Interview Question Creator/`, `LLM-Apps-with-Chainlit-main/`, `OpenAI/Telegram-chatbot/`, `RAG-Demo/app.py` from [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/generative-ai-mastery/Materials).

## Safe by default

For optional projects 14, 15: apply these checks when extending the guide.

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

---

## 1. Interview Question Creator (PDF → Questions → Answers → CSV)

An end-to-end project that turns a study PDF into a downloadable set of interview questions **and** answers.

### Architecture

```
Upload PDF (FastAPI /upload → static/docs)
   │
   ▼  /analyze
PyPDFLoader → full text
   ├─► TokenTextSplitter (large chunks: 10000 tokens, overlap 200)  → question generation
   └─► TokenTextSplitter (small chunks: 1000 tokens, overlap 100)   → answer retrieval (FAISS)
   │
   ▼
Question generation: summarize chain, chain_type="refine"
   PROMPT_QUESTIONS (first chunk) → REFINE_PROMPT_QUESTIONS (each next chunk refines/adds questions)
   │
   ▼
Split questions into a list, keep lines ending with '?' or '.'
   │
   ▼
For each question: RetrievalQA over FAISS (small chunks) → answer
   │
   ▼
Write Question,Answer rows to static/output/QA.csv → return path for download
```

### Key code ideas

```python
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter
from langchain_core.documents import Document

def file_processing(file_path):
    data = PyPDFLoader(file_path).load()
    text = "".join(page.page_content for page in data)

    # Large chunks: fewer LLM calls for generating questions
    big = TokenTextSplitter(chunk_size=10000, chunk_overlap=200).split_text(text)
    docs_for_questions = [Document(page_content=t) for t in big]

    # Small chunks: precise retrieval when answering
    docs_for_answers = TokenTextSplitter(chunk_size=1000, chunk_overlap=100).split_documents(docs_for_questions)
    return docs_for_questions, docs_for_answers
```

```python
# Legacy chain API: on LangChain 1.x it lives in langchain-classic (pip install langchain-classic)
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_core.prompts import PromptTemplate

PROMPT_QUESTIONS = PromptTemplate(template=prompt_template, input_variables=["text"])
REFINE_PROMPT_QUESTIONS = PromptTemplate(template=refine_template,
                                         input_variables=["existing_answer", "text"])

ques_gen_chain = load_summarize_chain(
    llm=llm_ques_gen, chain_type="refine",
    question_prompt=PROMPT_QUESTIONS, refine_prompt=REFINE_PROMPT_QUESTIONS,
)
questions = ques_gen_chain.invoke(docs_for_questions)["output_text"]
```

Prompt design (from `src/prompt.py`):
- **Initial prompt:** "You are an expert at creating questions based on coding materials... Create questions that will prepare the coders or programmers for their tests. Make sure not to lose any important information." + the text.
- **Refine prompt:** gives the existing questions plus the next chunk: "refine the existing questions or add new ones (only if necessary)... If the context is not helpful, provide the original questions."

### Why two chunk sizes?
- **Question generation** benefits from large context (fewer calls, broader coverage).
- **Answering** benefits from small chunks (focused retrieval, less noise).

### Why `TokenTextSplitter`?
It splits by **tokens** (using a tokenizer for the given model) rather than characters, which matches LLM context limits more accurately.

### The refine chain type
Processes documents sequentially: generate from the first chunk, then for each next chunk ask the model to refine the running result. Good for long documents; cost grows with the number of chunks (one call per chunk, sequential — cannot be parallelized like map-reduce).

### FastAPI pieces
- `POST /upload`: saves the uploaded PDF with `aiofiles`, returns the saved path.
- `POST /analyze`: runs the pipeline, writes `QA.csv` with `csv.writer`, returns the output file path.
- Jinja2 templates + static files serve the UI.

### Gotchas & improvements
- **Security:** the reference saves uploads using the client-provided `filename` — sanitize it (path traversal risk) and validate type/size.
- Splitting questions by `\n` and keeping lines ending in `?` or `.` is fragile; ask for JSON/structured output instead.
- Long PDFs → many sequential refine calls → slow and costly; consider map-reduce question generation or a queue (see [queued RAG](../03-RAG-Systems/QDRANT-RAG-AND-ASYNC-QUEUE.md)).
- Filter duplicate/near-duplicate questions.
- Generated answers are only as good as retrieval — evaluate them.

---

## 2. Chainlit OrderBot (conversational UI)

Chainlit builds chat UIs for LLM apps with little code ("like Streamlit for LLM apps").

```python
# app.py
import chainlit as cl
from src.llm import ask_order, messages

@cl.on_message
async def main(message: cl.Message):
    messages.append({"role": "user", "content": message.content})
    response = ask_order(messages)
    messages.append({"role": "assistant", "content": response})
    await cl.Message(content=response).send()
```

```python
# src/llm.py
from openai import OpenAI
from src.prompt import system_instruction
import os

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

client = OpenAI()
messages = [{"role": "system", "content": system_instruction}]

def ask_order(messages, model=OPENAI_MODEL, temperature=0):
    response = client.chat.completions.create(model=model, messages=messages, temperature=temperature, reasoning_effort="none")
    return response.choices[0].message.content
```

Run with `chainlit run app.py`.

**Prompt design — task-oriented bot:** the system prompt defines the bot's role ("Zomato OrderBot"), the **conversation flow** (greet → collect order → pickup or delivery → summarize → confirm → address if delivery → payment), style (short, friendly), and the **menu with prices** as context. It even instructs: "Think and check your calculation before asking for the final payment!" — a prompt-level guard for arithmetic, which should still be verified in code for real orders.

**Gotchas**
- The reference keeps `messages` as a **module-level global list**, shared by all users/sessions → conversations leak between users. Store history per session (e.g. `cl.user_session.set("messages", ...)`).
- `temperature=0` suits order-taking (consistent, factual).

---

## 3. Telegram Chatbot

The reference uses `aiogram` with command handlers and polling.

```
/start → welcome message
/help  → list commands
/clear → reset conversation context
any text → send to chat model → reply
```

```python
import os
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

# Conceptual flow (modern aiogram 3.x uses Router + Dispatcher.start_polling)
history_by_chat = {}   # per chat_id history

async def chatgpt(message):
    history = history_by_chat.setdefault(message.chat.id, [])
    history.append({"role": "user", "content": message.text})
    response = client.chat.completions.create(model=OPENAI_MODEL, messages=history)
    reply = response.choices[0].message.content
    history.append({"role": "assistant", "content": reply})
    await bot.send_message(chat_id=message.chat.id, text=reply)
```

**Gotchas in the reference**
- It stores only the **last assistant reply** in a single global `Reference` object and sends it back as an `assistant` message. That gives only one turn of context and **shares it across all users**.
- Keep full (or trimmed) history **per `chat_id`**, and make `/clear` reset only that chat.
- Bot tokens belong in `.env`.

---

## 4. Choosing a UI for LLM Apps

| Option | Best for | Notes |
|--------|----------|-------|
| **Streamlit** | Quick data/RAG demos | Script reruns on each interaction → cache with `st.cache_resource` |
| **Chainlit** | Chat-first LLM apps | Message hooks, sessions, streaming, file upload support |
| **FastAPI + HTML/JS** | Production APIs and custom frontends | Full control; pair with queues for long jobs |
| **Flask** | Simple web apps (reference audio/DALL·E demos) | Minimal |
| **Telegram / chat platforms** | Reaching users where they are | Per-chat state management needed |

---

## Practice
1. Build the Interview Question Creator pipeline in a notebook, then wrap it in FastAPI.
2. Build the Chainlit OrderBot with **per-session** history.
3. Build a Telegram bot that keeps per-chat history and supports `/clear`.

## Important Questions
See [IMPORTANT-QUESTIONS.md → GenAI app projects](../IMPORTANT-QUESTIONS.md#11-genai-app-projects--deployment-patterns).

**Back to:** [05-Advanced-Projects](README.md)

---

## 5. Deep Dive: App Engineering Details (Iteration 2)

### 5.1 Interview Question Creator — data and UI flow

The research notebook shows:
- `PyPDFLoader` returned **24 pages** for `SDG.pdf`, and some early pages had **empty `page_content`** (image-only/cover pages). Empty pages add nothing but can create empty chunks — filter them out.
- Joining all pages into one string **drops page metadata**; if you want page citations in answers, split page documents directly instead of concatenating.
- Large token chunks for question generation produced **1 chunk** for that PDF; answer chunks were smaller (**4** in the experiment).
- The generated question list is numbered (`1. ...?`), and the answers are appended to `answers.txt` in **append mode** (`"a"`) — reruns duplicate entries unless the file is cleared.

```python
pages = PyPDFLoader(file_path).load()
pages = [p for p in pages if p.page_content.strip()]      # drop empty pages
```

**Front-end flow** (`templates/index.html`):
```
User selects PDF
  → fetch POST /upload   (file + filename)  → server saves to static/docs
  → fetch POST /analyze  (pdf_filename)     → pipeline runs → static/output/QA.csv
  → download button href = ../<output_file>
```

**Gotchas & improvements**
- `/analyze` runs the whole LLM pipeline **synchronously** inside the request; long PDFs can time out. Move it to a background job/queue (see [queued RAG](../03-RAG-Systems/QDRANT-RAG-AND-ASYNC-QUEUE.md)) and return a job ID.
- A single fixed output name `QA.csv` means concurrent users overwrite each other's results — use unique filenames per request.
- Validate that `pdf_filename` is inside `static/docs/` before opening it (path traversal).
- Use `UploadFile` for streaming large uploads instead of reading the whole file into memory.

```python
from fastapi import UploadFile, File, HTTPException
from pathlib import Path
import uuid

UPLOAD_DIR = Path("static/docs").resolve()

async def save_pdf(pdf_file: UploadFile = File(...)):
    if pdf_file.content_type != "application/pdf":
        raise HTTPException(400, "Only PDF files are accepted")
    safe_name = f"{uuid.uuid4().hex}.pdf"          # ignore client-supplied filename
    dest = UPLOAD_DIR / safe_name
    with dest.open("wb") as f:
        while chunk := await pdf_file.read(1024 * 1024):
            f.write(chunk)
    return dest
```

### 5.2 Chainlit lifecycle & per-session state

```python
import chainlit as cl
from openai import AsyncOpenAI
import os

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

client = AsyncOpenAI()

@cl.on_chat_start
async def start():
    # Runs once per chat session → per-session history
    cl.user_session.set("messages", [{"role": "system", "content": system_instruction}])

@cl.on_message
async def main(message: cl.Message):
    messages = cl.user_session.get("messages")
    messages.append({"role": "user", "content": message.content})
    response = await client.chat.completions.create(model=OPENAI_MODEL, messages=messages, temperature=0, reasoning_effort="none")
    reply = response.choices[0].message.content
    messages.append({"role": "assistant", "content": reply})
    cl.user_session.set("messages", messages)
    await cl.Message(content=reply).send()
```

- `@cl.on_chat_start` initializes state for each session; `cl.user_session` isolates users.
- Use `AsyncOpenAI` (or async LangChain calls) so one slow request doesn't block other sessions.
- `.chainlit/config.toml` in the reference sets UI name ("Chatbot for Zomato"), enables the prompt playground and multimodal uploads, and shows `chainlit.md` as the welcome screen.

### 5.3 Telegram bot: async & state

- Telegram bots receive updates via **long polling** (`start_polling`) or **webhooks**; polling is simplest for development.
- Handlers are `async` — use async HTTP clients for LLM calls to avoid blocking the event loop.
- Keep state **per `chat.id`** (dict, Redis, or DB). The reference stores one global last reply.
- `skip_updates` controls whether messages received while the bot was offline are processed.
- Modern `aiogram` 3.x uses `Router`, `Dispatcher.start_polling(bot)`, and filters instead of `executor.start_polling` and `@dispatcher.message_handler`.

### 5.4 Flask audio/image demos

- Flask routes handle form uploads (`request.files["file"]`) and return `jsonify(...)`.
- `debug=True` enables the interactive debugger — **never** enable it in production (remote code execution risk).
- The DALL·E demo puts the prompt in the URL path (`/generateimages/<prompt>`); long prompts with special characters are safer in a POST body or query parameter.
- Close uploaded files (use `with open(...)`) to avoid leaking file handles.
