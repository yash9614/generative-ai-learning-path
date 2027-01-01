# Deep Dive: Vector Database Operations & LlamaIndex Internals

> Second-pass notes from `generative-ai-mastery/Materials` (`1.Chroma_DB_demo.ipynb`, `2.Pinecone_demo.ipynb`, `3.Weaviate_demo.ipynb`, `Custom_Chatbot_for_any_website.ipynb`, `LlamaIndex_demo.ipynb`, `Mistral_with_llamaindex.ipynb`, `financial-stock-llama-index_/`) in [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/generative-ai-mastery/Materials). Builds on [VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md](VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md); code uses current library APIs.

---

## 1. What the Reference Outputs Reveal

| Observation in reference output | Why it matters |
|---|---|
| Pinecone demo: `len(embeddings.embed_query("How are you!"))` → **1536** | The index **dimension must equal** the embedding model's output size (`text-embedding-ada-002` = 1536). A mismatch fails at upsert/query. |
| Pinecone demo: 168 chunks from two PDFs (`chunk_size=500`, `chunk_overlap=20`) | Small chunks + tiny overlap → many chunks; tune and evaluate. |
| Chroma demo: persisted `db/` folder contains `chroma.sqlite3` + a UUID folder of index files | Persistence is just files on disk — back them up / ship them (the demo zips `db/`). |
| Chroma demo: `retriever.search_type` → `'similarity'`, `search_kwargs` → `{'k': 2}` | Defaults are plain similarity with `k=4`; inspect them when results look off. |
| Chroma demo: printed sources include a **second, unrelated** article | Top-k always returns k results even if some are irrelevant → use score thresholds, MMR or reranking. |
| LlamaIndex demo: `Response` contains `source_nodes` with `NodeWithScore` | LlamaIndex responses carry the retrieved nodes and similarity scores — use them for citations/debugging. |
| LlamaIndex demo: documents carry metadata `file_name`, `file_path`, dates | File metadata is attached automatically — useful for filtering and citations. |
| Mistral notebook warns: `do_sample` is `False` but `temperature` is `0.0` | Harmless warning, but a reminder that temperature only applies when sampling. |

---

## 2. Similarity Scores & Thresholds

```python
# Returns (Document, score) pairs
results = vectorstore.similarity_search_with_score("How much money did Microsoft raise?", k=4)
for doc, score in results:
    print(round(score, 3), doc.metadata.get("source"))
```

- Score meaning depends on the store and metric (cosine similarity, dot product, or distance). For **distance** metrics, lower = closer; for **similarity**, higher = closer. Check your store's docs before comparing numbers.
- Use a **score threshold** retriever to drop weak matches instead of always stuffing k chunks:

```python
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.5, "k": 4},
)
```

- **MMR** reduces duplicate/near-duplicate chunks: `search_type="mmr"`, `search_kwargs={"k": 4, "fetch_k": 20, "lambda_mult": 0.5}` (`lambda_mult` trades relevance vs diversity).

---

## 3. Metadata Filtering

Store useful metadata at indexing time (`source`, `page`, `doc_type`, `tenant_id`, `date`), then filter at query time.

```python
# Chroma-style filter
retriever = vectordb.as_retriever(
    search_kwargs={"k": 3, "filter": {"source": "/content/new_articles/05-03-ai-powered-supply-chain-startup-pando-lands-30m-investment.txt"}}
)

# Qdrant / Pinecone style filters differ in syntax; via LangChain pass a filter dict/object
# results = store.similarity_search("revenue", k=3, filter={"doc_type": "earnings"})
```

Uses: per-user/tenant isolation, restricting to a document type or date range, and narrowing search before reranking.

---

## 4. Pinecone Specifics

- **Create the index with the right dimension and metric** (e.g. cosine) before upserting; serverless indexes choose a cloud/region.
- **Namespaces** partition one index (e.g. per customer or environment) so queries only search that partition.
- Metadata can be stored with vectors and filtered.
- Reference flow: `from_texts(...)` to create/upload → `from_existing_index(index_name, embeddings)` to reuse.
- Reference gotcha: the Pinecone demo falls back to a **hardcoded API key** if the env var is missing (`os.environ.get('PINECONE_API_KEY', '<key>')`). Never ship fallback secrets; fail loudly instead:

```python
import os
api_key = os.environ["PINECONE_API_KEY"]   # raises KeyError if missing
```

---

## 5. Weaviate Specifics

- Data is organised into **collections (classes)** with **properties**; the reference defines class `Chatbot` with a `content` property and `vectorizer: text2vec-openai`.
- You can let Weaviate vectorize (server-side module) or supply your own vectors from LangChain embeddings — be consistent.
- Weaviate supports **hybrid search** (keyword BM25 + vector) natively.
- Reference gotcha: `client.schema.delete_all()` wipes **all** collections — never run it against shared/production clusters.

---

## 6. Chroma Specifics

```python
from langchain_chroma import Chroma

vectordb = Chroma.from_documents(chunks, embedding, persist_directory="db", collection_name="news")
print(vectordb._collection.count())          # how many vectors are stored

# Inspect collections / reset
# vectordb.delete_collection()
```

- Re-running `from_documents` against an existing persisted collection can **duplicate** chunks. Use stable IDs (`ids=[...]`) or check counts.
- Pass the **same embedding function** when reloading.
- Chroma can run embedded (files) or as a server.

---

## 7. FAISS Specifics

```python
vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("faiss_index")
loaded = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
```

- Fast and free; good for prototypes and small/medium corpora.
- No built-in server, auth, or multi-tenant isolation; updates/deletes and metadata filtering are limited compared with vector DBs.
- Only load indexes you trust (pickle deserialization).

---

## 8. LlamaIndex: Documents, Nodes, Settings

```
Documents (files loaded by readers, with metadata)
   → Nodes (chunks with metadata + relationships)
   → Index (VectorStoreIndex stores node embeddings)
   → Retriever / Query Engine / Chat Engine
```

Modern configuration uses `Settings` instead of the older `ServiceContext`:

```python
from llama_index.core import Settings, VectorStoreIndex, SimpleDirectoryReader
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI
import os

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

Settings.llm = OpenAI(model=OPENAI_MODEL, reasoning_effort="none", additional_kwargs={"temperature": 0})
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-base-en-v1.5")
Settings.chunk_size = 1024
Settings.chunk_overlap = 20

docs = SimpleDirectoryReader("data").load_data()
index = VectorStoreIndex.from_documents(docs)
```

(Package names for integrations vary by version; in older versions the reference imports `HuggingFaceBgeEmbeddings` from LangChain and wraps local models with `HuggingFaceLLM`.)

### Persistence layout
`storage_context.persist()` writes files such as `docstore.json`, `index_store.json`, `vector_store.json`, and `graph_store.json` (visible in the financial-stock project's `storage/` folder). Reload with `StorageContext.from_defaults(persist_dir=...)` + `load_index_from_storage(...)`, using the **same embedding model**.

---

## 9. Query Engine vs Chat Engine vs Retriever

| Interface | Use | Memory |
|-----------|-----|--------|
| `index.as_retriever(similarity_top_k=3)` | Get raw matching nodes (build your own prompt) | None |
| `index.as_query_engine(...)` | One-shot question → answer over the index | Stateless |
| `index.as_chat_engine(...)` | Multi-turn conversation over the index | Keeps chat history; often condenses follow-ups into standalone queries |

```python
qe = index.as_query_engine(similarity_top_k=3, response_mode="compact")
resp = qe.query("What is LlamaIndex?")
print(resp.response if hasattr(resp, "response") else resp)
for n in resp.source_nodes:
    print(round(n.score, 3), n.node.metadata.get("file_name"))

chat_engine = index.as_chat_engine(chat_mode="condense_plus_context")
print(chat_engine.chat("What is LlamaIndex?"))
print(chat_engine.chat("How does it store data?"))   # follow-up uses history
```

### Response modes (how retrieved nodes become an answer)
| Mode | Behaviour | Trade-off |
|------|-----------|-----------|
| `compact` (default-like) | Packs as many nodes as fit into fewer prompts | Fewer calls, good default |
| `refine` | Builds an answer, then refines it with each next node | More calls, sequential |
| `tree_summarize` | Summarizes nodes in a tree bottom-up | Good for summaries across many nodes |
| `simple_summarize` | Truncates/concatenates all nodes into one prompt | Fast, may truncate |
| `no_text` | Returns retrieved nodes without LLM synthesis | For inspection/retrieval only |

---

## 10. Local LLM + LlamaIndex Checklist (from the Mistral notebook)

- Match the model's **chat template** (`<|USER|> ... <|ASSISTANT|>` wrapper for Mistral Instruct, system prompt).
- Use `do_sample=False` for deterministic answers in Q&A.
- Load in 8-bit/4-bit or float16 to fit GPU memory; `device_map="auto"`.
- Local embedding models (`all-mpnet-base-v2`, BGE) avoid API costs; keep the same model for indexing and querying.

---

## Practice
1. Print similarity scores for 5 queries and choose a threshold.
2. Add metadata (`doc_type`) to chunks and filter retrieval by it.
3. Persist a Chroma collection, rerun indexing, and check whether the count doubled.
4. Compare LlamaIndex query engine vs chat engine on follow-up questions; inspect `source_nodes`.

## Important Questions
See [IMPORTANT-QUESTIONS.md → Vector stores deep dive](../IMPORTANT-QUESTIONS.md#10-vector-stores-llamaindex--rag-apps) and [Debugging scenarios](../IMPORTANT-QUESTIONS.md#13-spot-the-bug--production-debugging-scenarios).

**Back to:** [03-RAG-Systems](README.md) · [Vector Stores & RAG Apps](VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md)
