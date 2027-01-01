# LangChain 1.0 Architecture, Runnables, Document Loaders & Splitters

> Combined from three references:
> - [sourangshupal/genai-langchain-tutorials](https://github.com/sourangshupal/genai-langchain-tutorials) (Sourangshu Pal, Krish Naik Academy) — `01_Introduction_and_Fundamentals`, `02_Document_Loaders`, `03_Text_Splitting_Strategies`.
> - [telusko-aliens/agentic-ai-engineering-with-python](https://github.com/telusko-aliens/agentic-ai-engineering-with-python) (Telusko) — `Getting Started with LangChain` (23-08-2026, 29-08-2026), `Data Modeling with Pydantic`.
> - [yash9614/agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path) — `LANGCHAIN-CORE-BUILDING-BLOCKS.md` and `LANGCHAIN-RUNNABLES-LOADERS-AND-RETRIEVERS.md`.

## Safe by default

For optional project 24: apply these checks when extending the guide.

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

Builds on [LangChain Building Blocks & Memory](LANGCHAIN-BUILDING-BLOCKS-AND-MEMORY.md), which covers models, prompt templates, LCEL chains and memory. This guide goes deeper into the pieces every LangChain RAG pipeline and agent is built from.

## 1. LangChain 1.0 package layout

| Package | Purpose | Example imports |
|---------|---------|-----------------|
| `langchain-core` | Core abstractions | `Document`, `ChatPromptTemplate`, `StrOutputParser`, `RunnableLambda` |
| `langchain` | High-level APIs such as `create_agent` | `from langchain.agents import create_agent` |
| `langchain-community` | Community integrations | `PyPDFLoader`, `CSVLoader`, `WikipediaRetriever` |
| `langchain-openai`, `langchain-google-genai`, `langchain-ollama`, `langchain-huggingface` | Provider integrations | `ChatOpenAI`, `OpenAIEmbeddings`, `ChatOllama` |
| `langchain-text-splitters` | Splitters | `RecursiveCharacterTextSplitter` |
| `langchain-classic` | Legacy APIs kept for compatibility | `LLMChain`, `AgentExecutor`, `RetrievalQA` |

Many tutorials online use older imports (`from langchain.chains import LLMChain`, `initialize_agent`). If an import fails, check which LangChain version and package the tutorial targets, and pin versions in `requirements.txt`.

## 2. Three ways to call a model

| Way | Example | When |
|-----|---------|------|
| Raw HTTP (`requests`) | `POST /v1/chat/completions` with `Authorization: Bearer <key>` | Understand what the SDK does |
| Provider SDK | `OpenAI().responses.create(...)` → `response.output_text` | Provider-specific features |
| LangChain chat model | `ChatOpenAI(model="gpt-6-luna").invoke("...")` → `response.content` | Same interface across providers; composable in chains and agents |

LangChain's value: swap `ChatOpenAI`, `ChatHuggingFace` or `ChatOllama` without rewriting prompts, parsers or tools.

```python
# Hugging Face hosted endpoint
endpoint = HuggingFaceEndpoint(repo_id="meta-llama/Llama-3.1-8B-Instruct",
                               task="text generation", max_new_tokens=200, temperature=0.3)
model = ChatHuggingFace(llm=endpoint)

# Local model via Ollama
model = ChatOllama(model="mistral:latest", temperature=0)
```

## 3. Messages and token usage

```python
from langchain_core.messages import SystemMessage, HumanMessage

messages = [
    SystemMessage(content="You are a python trainer. Answer only python questions."),
    HumanMessage(content="tell me about python?"),
]
response = model.invoke(messages)
print(response.content)
print(response.usage_metadata)     # input / output / total tokens

messages.append(response)         # keep the AI reply for multi-turn memory
messages.append(HumanMessage(content="Now give me the first thing I should build."))
```

- **System** sets role and rules; **human** is user input; the returned **AI message** must be appended for multi-turn chat. Agents also add **tool messages**.
- `usage_metadata` is how you track cost per call.

## 4. Documents and metadata

A `Document` has `page_content` (text) and `metadata` (a dict such as `source`, `page`).

```python
from langchain_core.documents import Document

doc = Document(
    page_content="RAG combines retrieval and generation.",
    metadata={"source": "intro.txt", "category": "AI"},
)
```

Metadata matters for **citations**, **metadata filtering**, **debugging retrieval** and **access control**. `split_documents` copies metadata to every chunk.

## 5. The Runnable interface and LCEL

Every component — prompts, models, parsers, retrievers, chains — is a **Runnable** with the same methods:

| Method | Purpose |
|--------|---------|
| `.invoke(x)` | One input |
| `.batch([x1, x2])` | Many inputs (can run in parallel) |
| `.stream(x)` | Stream output chunks |
| `.ainvoke` / `.abatch` / `.astream` | Async versions for web servers |

```python
from langchain_core.runnables import RunnableLambda

upper = RunnableLambda(lambda t: t.upper())
prefix = RunnableLambda(lambda t: f"RESULT: {t}")
chain = upper | prefix
print(chain.invoke("hello langchain"))     # RESULT: HELLO LANGCHAIN
print(chain.batch(["a", "b"]))             # ['RESULT: A', 'RESULT: B']
```

`RunnableLambda` wraps any Python function so it can be piped, for example to format retrieved documents.

### Runnable dictionaries, `RunnablePassthrough`, `RunnableParallel`

A dict of runnables builds several prompt variables from one input:

```python
from langchain_core.runnables import RunnablePassthrough

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt | llm | StrOutputParser()
)
answer = rag_chain.invoke("What is RAG?")
```

- `RunnablePassthrough()` forwards the input unchanged (here the question string).
- `retriever | format_docs` retrieves documents and turns them into context text.
- `RunnableParallel` runs branches on the same input and returns a dict of results.

```mermaid
flowchart LR
    Q[Question string] --> D{"dict of runnables"}
    D -->|context| R[retriever]
    R --> F[format_docs]
    D -->|question| P[RunnablePassthrough]
    F --> PR[Prompt]
    P --> PR
    PR --> L[LLM]
    L --> S[StrOutputParser]
    S --> A[Answer]
```

Notebook 01 compares a manual RAG implementation (50+ lines with raw SDKs and FAISS) with this LCEL version (about 10 lines).

## 6. Output parsers and structured output

| Parser | Returns | Use |
|--------|---------|-----|
| `StrOutputParser()` | Plain string | Most text chains |
| `JsonOutputParser()` | Parsed dict | When the prompt asks for JSON |
| `with_structured_output(Model)` | Validated Pydantic object | Reliable structured results |

`JsonOutputParser` does not validate keys or types. For data that drives code, prefer schema-validated structured output.

## 7. Streaming and multimodal input

```python
for chunk in chain.stream({"topic": "how HTTP works"}):
    print(chunk, end="", flush=True)

message = HumanMessage(content=[
    {"type": "text", "text": "What animal is in this photo?"},
    {"type": "image", "base64": encoded, "mime_type": "image/jpeg"},
])
```

Streaming improves perceived latency in chat UIs. Images are passed as parts of a `HumanMessage` content list, by URL or base64.

## 8. Document loaders

| Loader | Input | Notes |
|--------|-------|-------|
| `PyPDFLoader` | PDF | One document per page; metadata `source`, `page` |
| `CSVLoader` | CSV | One document per row; `source_column` sets metadata source |
| `JSONLoader` | JSON | **jq** expressions such as `.articles[]` or `.articles[].content`; needs the `jq` package |
| `UnstructuredHTMLLoader` | Local HTML | Extracts text |
| `WebBaseLoader` | URLs | HTTP requests; pages include navigation and boilerplate |
| `TextLoader` | TXT / Markdown | Plain text |
| `DirectoryLoader` | Folder | Applies a loader to many files matched by a glob |

- `.load()` returns all documents; `.lazy_load()` yields them one at a time — better for large PDFs or many files. A lazy generator can only be consumed once.
- PDF pages can be empty (scanned images); filter empty documents.
- Clean menus and footers from web pages or retrieval quality suffers.

## 9. Text splitters

| Splitter | How it splits | Use |
|----------|---------------|-----|
| `RecursiveCharacterTextSplitter` | Tries separators in order (paragraphs → lines → sentences → words) | Default for most text |
| `CharacterTextSplitter` | One separator | Simple, predictable structure |
| `RecursiveCharacterTextSplitter.from_language(Language.PYTHON, ...)` | Code-aware separators | Source code |
| `HTMLHeaderTextSplitter` | By HTML headings | Keep sections with header metadata |
| `RecursiveJsonSplitter` | JSON structure | Nested JSON |
| `TokenTextSplitter` | By tokens | Respect model token limits |

**Overlap** repeats some text between neighbouring chunks so ideas split across a boundary are not lost. Larger chunks keep more context but dilute relevance; smaller chunks retrieve precisely but may miss context.

## 10. Pydantic for reliable data

| Feature | Use |
|---------|-----|
| `BaseModel` + type hints | Define tool arguments, state and outputs |
| `Field(gt=0, min_length=..., description=...)` | Constraints and descriptions the model sees |
| `Literal[...]` | Restrict values to allowed choices |
| `field_validator` / `model_validator` | Clean or reject values; rules across fields |
| `model_dump` / `model_dump_json` | Store or send data |

```python
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.tools import tool

class ConvertInput(BaseModel):
    amount: float = Field(description="How many rupees to convert", gt=0)
    currency: Literal["USD", "EUR", "GBP"] = Field(description="Currency to convert into")

@tool("convert_from_rupees", args_schema=ConvertInput)
def convert_from_rupees(amount: float, currency: str) -> str:
    """Convert an amount in Indian rupees into another currency."""
    rates = {"USD": 0.012, "EUR": 0.011, "GBP": 0.0094}
    return f"{amount} rupees is about {amount * rates[currency]:.2f} {currency}"
```

Negative amounts or unsupported currencies are rejected before the tool body runs.

## Practice

- [ ] Call a model with raw HTTP, the SDK and `ChatOpenAI`; compare.
- [ ] Build a `RunnableLambda` chain and run it with `invoke` and `batch`.
- [ ] Load PDF, CSV and JSON files and inspect metadata.
- [ ] Compare `RecursiveCharacterTextSplitter` with and without overlap.
- [ ] Add a Pydantic `args_schema` to a tool and test invalid inputs.

**Next:** [RAG Retrieval Patterns](../03-RAG-Systems/LANGCHAIN-RETRIEVAL-PATTERNS.md) · [LangChain Agents & Middleware](../04-Agents-and-LangGraph/LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md) · [Important Questions §16](../IMPORTANT-QUESTIONS.md#16-langchain-10-runnables-retrieval--agents-cross-repo)
