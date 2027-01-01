# Vector Stores Compared, LlamaIndex, Website Chatbots & RAG App UIs

> Source inspiration: `generative-ai-mastery/Materials` — `1.Chroma_DB_demo.ipynb`, `2.Pinecone_demo.ipynb`, `3.Weaviate_demo.ipynb`, `Custom_Chatbot_for_any_website.ipynb`, `RAG-Demo/`, `RAG-gemini/`, `LlamaIndex_demo.ipynb`, `Mistral_with_llamaindex.ipynb`, `financial-stock-llama-index_/`, `open llm/Code/Website_bot_using_Llama2,_Pinecone_&_LangChain.ipynb` from [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/generative-ai-mastery/Materials). Complements [QDRANT-RAG-AND-ASYNC-QUEUE.md](QDRANT-RAG-AND-ASYNC-QUEUE.md) and [PRODUCTION-RAG-GUIDE.md](PRODUCTION-RAG-GUIDE.md).

## Safe by default

For optional projects 13, 16: apply these checks when extending the guide.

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

## 1. The Common RAG Skeleton

Every reference notebook follows the same skeleton — only the **loader**, **vector store**, **embeddings** and **LLM** change:

```
Load (PDF / TXT dir / URLs)
  → Split (Recursive/Character splitter, chunk_size + overlap)
  → Embed (OpenAI / Gemini / Hugging Face sentence-transformers)
  → Store (Chroma / Pinecone / Weaviate / FAISS / Qdrant)
  → Retrieve (as_retriever, k)
  → Generate (RetrievalQA / create_retrieval_chain / query engine)
```

| Reference notebook | Loader | Embeddings | Vector store | Chain |
|---|---|---|---|---|
| Chroma demo | `DirectoryLoader` + `TextLoader` (news `.txt`) | OpenAI | **Chroma** (persisted to `db/`) | `RetrievalQA` (stuff) + sources |
| Pinecone demo | `PyPDFDirectoryLoader` | OpenAI | **Pinecone** (managed) | `RetrievalQA` |
| Weaviate demo | `DirectoryLoader` (PDFs) | OpenAI | **Weaviate** (cloud cluster, schema class) | `load_qa_chain` |
| Website chatbot | `UnstructuredURLLoader` | OpenAI / HF | **FAISS** (local) | `RetrievalQAWithSourcesChain` |
| RAG-Demo | `UnstructuredURLLoader` | OpenAI | Chroma | `create_retrieval_chain` + Streamlit |
| RAG-gemini | `PyPDFLoader` | Gemini embeddings | Chroma | `create_retrieval_chain` + Streamlit |
| LlamaIndex demos | `SimpleDirectoryReader` | HF BGE / mpnet | LlamaIndex index (persisted) | `as_query_engine` |

---

## 2. Vector Stores Compared

| Store | Type | Strengths | Watch out for |
|-------|------|-----------|---------------|
| **FAISS** | Library, in-process | Fast, free, simple; `save_local` / `load_local` | Not a server: you manage persistence, updates, filtering, scaling |
| **Chroma** | Embedded / local server | Easy local persistence (`persist_directory`), metadata filters | Less suited to large distributed workloads |
| **Qdrant** | Server (Docker) / cloud | Filtering, persistence, production features | Run/operate the service |
| **Pinecone** | Managed cloud | No infra, scales, namespaces | Cost, data leaves your infra, API key needed |
| **Weaviate** | Self-hosted / cloud | Schema (classes/properties), hybrid search, modules | Schema setup; cluster credentials |

### Chroma: persist and reload
```python
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

embedding = OpenAIEmbeddings()
vectordb = Chroma.from_documents(documents=chunks, embedding=embedding, persist_directory="db")

# later / in another process
vectordb = Chroma(persist_directory="db", embedding_function=embedding)
retriever = vectordb.as_retriever(search_kwargs={"k": 2})
docs = retriever.invoke("How much money did Microsoft raise?")
```

### Pinecone: create once, reuse
```python
# First time: upload
# docsearch = PineconeVectorStore.from_documents(chunks, embeddings, index_name="test")
# Later: connect to the existing index
# docsearch = PineconeVectorStore.from_existing_index("test", embeddings)
```
(The reference uses the legacy `langchain.vectorstores.Pinecone` and `pinecone.init`; current code uses `langchain_pinecone.PineconeVectorStore`.)

### Weaviate: schema-based
The reference defines a class `Chatbot` with a `content` property and `vectorizer: text2vec-openai`, connects with an API key, then `vectorstore.add_texts(texts, metadatas)`. Note it calls `client.schema.delete_all()` before creating the schema — fine for demos, destructive in shared environments.

---

## 3. Retrievers & `k`

```python
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})
retrieved_docs = retriever.invoke("What services do they provide?")
```

- `k` = number of chunks returned. Too small → missing context; too large → noise, cost, context overflow.
- Other search types: `mmr` (maximal marginal relevance — balances relevance and diversity), `similarity_score_threshold`.

### Returning sources
The Chroma demo sets `return_source_documents=True` and prints `source.metadata['source']` for each retrieved document — the basis of citations.

---

## 4. Modern RAG Chain (LCEL)

The reference RAG demos used `create_retrieval_chain` + `create_stuff_documents_chain`. On LangChain 1.x those helpers are **not** in `langchain.chains` any more (`ModuleNotFoundError: No module named 'langchain.chains'`); they live in `langchain-classic` for legacy code. The current, recommended way is to build the same retrieval chain with LCEL:

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_groq import ChatGroq   # or: from langchain_openai import ChatOpenAI
import os

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, say that you don't know. "
    "Use three sentences maximum and keep the answer concise."
    "\n\n{context}"
)
prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", "{input}")])

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.3)   # OpenAI alternative: ChatOpenAI(model=OPENAI_MODEL, ...)

def format_docs(docs):
    """'Stuff' all retrieved docs into one context string."""
    return "\n\n".join(d.page_content for d in docs)

# retriever and question run in parallel; then context is formatted, prompted, answered
rag_chain = RunnableParallel(
    context=RunnableLambda(lambda x: x["input"]) | retriever,
    input=RunnableLambda(lambda x: x["input"]),
) | RunnablePassthrough.assign(
    answer=RunnablePassthrough.assign(context=lambda x: format_docs(x["context"]))
    | prompt | llm | StrOutputParser()
)

response = rag_chain.invoke({"input": "What kind of services do they provide?"})
print(response["answer"])
print(response["context"])   # retrieved documents
```

- `format_docs` = "stuff" all retrieved docs into the prompt (what `create_stuff_documents_chain` did).
- The `RunnableParallel` + `RunnablePassthrough.assign` chain = retriever → prompt → LLM (what `create_retrieval_chain` did); it returns `answer` and `context`, so existing code that reads `response["answer"]` keeps working.
- Legacy path only: `pip install langchain-classic`, then `from langchain_classic.chains import create_retrieval_chain` and `from langchain_classic.chains.combine_documents import create_stuff_documents_chain`.
- Other combine strategies for many/large docs: **map-reduce**, **refine**, **map-rerank** (more LLM calls).

### Provider swap: Gemini
`RAG-gemini` keeps the same chain but uses `GoogleGenerativeAIEmbeddings(model="models/embedding-001")` and `ChatGoogleGenerativeAI(model="gemini-1.5-pro")` with `GOOGLE_API_KEY` in `.env` — a good example of swapping providers. These are the historical models of the original demo and have been shut down; use `gemini-embedding-2` and `gemini-3.5-flash-lite` (omit `temperature`) today.

---

## 5. Custom Chatbot for Any Website

```python
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

urls = [
    "https://blog.example.com/llama-2-review",
    "https://example.com/blog/mpt-7b",
]
docs = UnstructuredURLLoader(urls=urls).load()
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)

vectorstore = FAISS.from_documents(chunks, OpenAIEmbeddings())
vectorstore.save_local("faiss_index")
# vectorstore = FAISS.load_local("faiss_index", OpenAIEmbeddings(), allow_dangerous_deserialization=True)
```

Then plug `vectorstore.as_retriever()` into the RAG chain above. The reference uses `RetrievalQAWithSourcesChain`, which returns an `answer` plus `sources`.

**Gotchas**
- Web pages include navigation, cookie banners and footers → noisy chunks; clean text or use a better extractor.
- Respect site terms and `robots.txt`; don't scrape private content.
- `UnstructuredURLLoader` needs `unstructured` (+ `nltk` data such as `punkt`).
- Loading a saved FAISS index requires `allow_dangerous_deserialization=True` because it unpickles data — only load indexes you created/trust.

---

## 6. LlamaIndex Basics

LlamaIndex is an alternative framework focused on **indexing and querying data** for LLM apps.

| LlamaIndex | LangChain rough equivalent |
|------------|---------------------------|
| `SimpleDirectoryReader` | Document loaders |
| `VectorStoreIndex.from_documents` | Split + embed + vector store |
| `index.as_query_engine()` | Retrieval chain |
| `index.as_retriever()` | Retriever |
| `storage_context.persist()` / `load_index_from_storage` | Persisting/loading a vector store |

```python
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, load_index_from_storage

documents = SimpleDirectoryReader("data").load_data()
index = VectorStoreIndex.from_documents(documents)

index.storage_context.persist(persist_dir="./storage")

# reload later
storage_context = StorageContext.from_defaults(persist_dir="./storage")
index = load_index_from_storage(storage_context)

query_engine = index.as_query_engine()
print(query_engine.query("What is LlamaIndex?"))
```

The reference `LlamaIndex_demo` pairs a PaLM LLM with `HuggingFaceBgeEmbeddings("BAAI/bge-base-en")`; `Mistral_with_llamaindex` runs a **local** `Mistral-7B-Instruct` via `HuggingFaceLLM` (with a `<|USER|>{query_str}<|ASSISTANT|>` wrapper prompt matching the model's chat format, and 8-bit loading) plus `sentence-transformers/all-mpnet-base-v2` embeddings. (Class names like `ServiceContext` belong to older LlamaIndex versions; current versions use `Settings`.)

### Financial Stock Analysis with LlamaIndex (project pattern)
The reference project is organised as a small pipeline:
1. `01_fetch_data.py` — download and unzip news articles.
2. `02_index_news.py` — `SimpleDirectoryReader('articles')` → build index → `storage_context.persist()`.
3. `03_query_news.py` — load persisted index → `query_engine.query(...)`.
4. `app.py` — **Streamlit** UI: choose "Single Stock Outlook" or "Competitor Analysis", enter symbols, generate a report from the indexed news.

Lesson: **index offline once, query many times** — the same separation as in the Qdrant RAG guide.

---

## 7. RAG App UIs with Streamlit

```python
import streamlit as st

st.title("RAG App Demo")
query = st.chat_input("Ask me anything:")
if query:
    response = rag_chain.invoke({"input": query})
    st.write(response["answer"])
```

**Gotcha:** Streamlit reruns the whole script on every interaction, so the reference apps **rebuild the vector store on every question**. Cache expensive setup:

```python
@st.cache_resource
def get_rag_chain():
    ...  # load, split, embed, index once
    return rag_chain
```

---

## Practice
1. Build the same RAG pipeline with two different vector stores (e.g. FAISS and Chroma) and compare.
2. Build a website chatbot from 3–4 URLs and return sources with answers.
3. Rebuild a RAG demo with LlamaIndex and compare the code with LangChain.
4. Wrap a RAG chain in Streamlit with `st.cache_resource`.

## Important Questions
See [IMPORTANT-QUESTIONS.md → Vector stores, LlamaIndex & RAG apps](../IMPORTANT-QUESTIONS.md#10-vector-stores-llamaindex--rag-apps).

**Back to:** [03-RAG-Systems](README.md)
