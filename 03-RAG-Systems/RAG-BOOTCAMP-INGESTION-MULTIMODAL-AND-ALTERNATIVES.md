# RAG Bootcamp: Ingestion & Parsing, Semantic Chunking, Multimodal RAG, PageIndex, CAG & Graph DB Q&A

> Source: [yash9614/Ultimate-gar-Bootcamp-Using-angchain-angGraph-Lngsmith](https://github.com/yash9614/Ultimate-gar-Bootcamp-Using-angchain-angGraph-Lngsmith) — `0-DataIngestParsing/`, `1-semantichunking.ipynb`, `1-multimodalopenai.ipynb`, `PageIndex_Vectorless_RAG_CrashCourse (1).ipynb`, `cache_augment_generation.ipynb`, `graphdb/`, and the Chroma, FAISS, Pinecone, AstraDB and in-memory vector store notebooks.

## Safe by default

For optional projects 31, 34, 35, 38: apply these checks when extending the guide.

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

Complements [Production RAG Guide](PRODUCTION-RAG-GUIDE.md), [Vector Stores, LlamaIndex & RAG Apps](VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md), [Vector DB & LlamaIndex Deep Dive](VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md) and [LangChain Retrieval Patterns](LANGCHAIN-RETRIEVAL-PATTERNS.md). LangGraph RAG architectures and LangSmith evaluation are in [LangGraph RAG Architectures & LangSmith Evaluation](../04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md).

## 1. Data ingestion and parsing (`0-DataIngestParsing/`)

Every source becomes LangChain `Document` objects with `page_content` and `metadata`. Metadata (file name, page, row, source) is what makes citations and filtering possible.

| Source | Loaders / approach | Notes from the notebooks |
|--------|--------------------|--------------------------|
| Text | `TextLoader`, `DirectoryLoader` for folders | Metadata includes `source` |
| PDF | `PyPDFLoader`, `PyMuPDFLoader` | PyPDF is simple and keeps page numbers; PyMuPDF is fast. Extracted text can contain ligatures (`ﬁ`) and extra whitespace — clean it before splitting |
| Word | `Docx2txtLoader`, `UnstructuredWordDocumentLoader` | Unstructured keeps more structure |
| CSV / Excel | `CSVLoader` (one document per row), custom pandas processing, `UnstructuredExcelLoader` | Row-based documents are simple but lose table context; custom processing can combine columns into meaningful text and add metadata |
| JSON / JSONL | `JSONLoader` with `jq_schema`, custom processing | JSONL has one JSON object per line |
| SQL databases | `SQLDatabase` / `SQLDatabaseLoader`, custom SQL → `Document` conversion | Turn rows into readable text and keep table/row metadata |

```mermaid
flowchart LR
    A[Text / PDF / Word / CSV / Excel / JSON / SQL] --> B[Loaders]
    B --> C[Documents + metadata]
    C --> D[Clean text]
    D --> E[Split into chunks]
    E --> F[Embed]
    F --> G[Vector store]
```

## 2. Semantic chunking

`1-semantichunking.ipynb` builds a chunker from scratch:

1. Split the text into sentences.
2. Embed each sentence.
3. Compare neighbouring sentences with cosine similarity.
4. Keep grouping sentences while similarity is at least a `threshold` (the notebook uses `0.7`); start a new chunk when similarity drops.

```python
from sklearn.metrics.pairwise import cosine_similarity as _cs

def cosine_similarity(a, b):
    return float(_cs([a], [b])[0][0])

class ThresholdSemanticChunker:
    def __init__(self, model, threshold=0.7):
        self.model, self.threshold = model, threshold

    def split(self, sentences):
        embeddings = self.model.encode(sentences)
        chunks, current = [], [sentences[0]]
        for i in range(1, len(sentences)):
            sim = cosine_similarity(embeddings[i - 1], embeddings[i])
            if sim >= self.threshold:
                current.append(sentences[i])
            else:
                chunks.append(" ".join(current))
                current = [sentences[i]]
        chunks.append(" ".join(current))
        return chunks
```

- **Higher threshold** → stricter grouping → smaller, more focused chunks.
- **Lower threshold** → larger chunks that may mix topics.
- Trade-off vs fixed-size recursive splitting: chunks follow topic boundaries, but it needs an embedding pass over all sentences, and chunk sizes vary.

## 3. Retrieval techniques recap

The bootcamp also has notebooks on **hybrid retrieval** (FAISS dense + BM25 sparse combined with `EnsembleRetriever`), **MMR** (`search_type="mmr"` for diverse results), **LLM reranking** of hybrid results, **query expansion**, **query decomposition** (answer sub-questions, then combine), and **HyDE** (embed a hypothetical answer). These are covered in [LangChain Retrieval Patterns](LANGCHAIN-RETRIEVAL-PATTERNS.md) and [Production RAG Guide](PRODUCTION-RAG-GUIDE.md); the bootcamp versions add the `HypotheticalDocumentEmbedder` wrapper and a reranking prompt whose LLM output is parsed back into an order.

Vector stores shown: `InMemoryVectorStore`, FAISS (save/load), Chroma, **Pinecone**, and **AstraDB** (DataStax). Each is wrapped as a retriever with `.as_retriever()`.

## 4. Multimodal RAG (PDF with images)

`1-multimodalopenai.ipynb` builds RAG over PDFs containing text and images:

1. Load **CLIP** (`openai/clip-vit-base-patch32`), which embeds text and images into the **same** vector space.
2. Extract text and images from the PDF; split text into chunks.
3. Embed text chunks with CLIP text features and images with CLIP image features; keep `type` (`text`/`image`) and `page` in metadata.
4. Store all vectors in one FAISS index built from precomputed embeddings (`FAISS.from_embeddings`).
5. At query time, embed the question with CLIP text features and search the unified index.
6. Build a multimodal message: text context plus retrieved images, and send it to a vision-capable chat model.

```mermaid
flowchart LR
    P[PDF] --> T[Text chunks]
    P --> I[Images]
    T --> CT[CLIP text embedding]
    I --> CI[CLIP image embedding]
    CT --> V[Unified FAISS index]
    CI --> V
    Q[Question] --> CQ[CLIP text embedding]
    CQ --> V
    V --> M[Multimodal message: text + images]
    M --> L[Vision LLM]
    L --> A[Answer]
```

Gotchas: CLIP truncates text to 77 tokens, so text chunks must be short; images must be stored (paths or base64) so they can be passed to the vision model later.

## 5. PageIndex: vectorless, reasoning-based RAG

The PageIndex crash course describes **"No Vector DB, No Chunking"** retrieval:

1. Upload a PDF; PageIndex builds a hierarchical **tree index** (sections and subsections with `node_id`, `title`, `page_index`, summary).
2. **LLM tree search:** send the question plus a compressed tree (titles and short summaries) to an LLM, which reasons about which `node_id`s contain the answer.
3. Fetch those sections and generate the answer from them.
4. **Expert-guided retrieval:** add domain routing rules to the retrieval prompt, e.g. "risk factor queries → Part I, Item 1A" or "EBITDA → MD&A".

| | Vector RAG | PageIndex |
|--|-----------|-----------|
| Index | Chunks + embeddings | Document tree |
| Retrieval | Similarity search | LLM reasoning over structure |
| Strength | Fast, scales to many documents | Follows document structure; good for long structured documents |
| Weakness | Similarity ≠ relevance | LLM call per retrieval (latency, cost); tree quality matters |
| Domain rules | Often need embedding fine-tuning or metadata | Add rules to the prompt |

## 6. Cache-Augmented Generation (CAG) and semantic caching

The notebook defines **CAG** as a retrieval-free approach: preload relevant documents into the model's context window, precompute the key–value (KV) cache, and reuse it at inference time.

The code then demonstrates two caching patterns:

- **Exact-match response cache:** a dict keyed by the query string. "give me 500 words on langgraph?" misses a cached "can you give me 500 words on langgraph?" because the strings differ.
- **Semantic cache in front of RAG:** normalize the question (strip, lowercase), search a FAISS cache of previous questions, and if the nearest distance is within `CACHE_DISTANCE_THRESHOLD` (and within `CACHE_TTL_SEC` if set), return the cached answer. Otherwise retrieve, generate, and write the new question–answer pair to the cache.

```mermaid
flowchart LR
    Q[Question] --> N[normalize_query]
    N --> C{semantic_cache_lookup}
    C -->|hit| R[respond_from_cache]
    C -->|miss| RT[retrieve]
    RT --> G[generate]
    G --> W[cache_write]
    R --> O[Answer]
    W --> O
```

Gotchas:
- An empty FAISS index errors if searched, so the notebook checks `index.ntotal == 0` first.
- FAISS L2 distance: **lower means more similar**, so the threshold is a maximum.
- A loose threshold returns cached answers to different questions; cached answers can go stale when documents change — use TTL or invalidate on re-index.
- Cache answers per user or tenant if they depend on private data.

## 7. Question answering over a graph database (Neo4j)

`graphdb/experiments.ipynb` and `graphdb/promptstatergies.ipynb`:

1. Connect with `Neo4jGraph(url=..., username=..., password=...)` (credentials should come from environment variables — see note below).
2. Load the movies dataset with Cypher (`LOAD CSV ... MERGE ...`), creating `Movie`, `Person` and `Genre` nodes and `ACTED_IN`, `DIRECTED`, `IN_GENRE` relationships.
3. `graph.refresh_schema()` and `graph.schema` give the LLM the schema.
4. `GraphCypherQAChain.from_llm(graph=graph, llm=llm)` turns a question into Cypher, runs it, and answers from the results.
5. **Few-shot prompting:** `FewShotPromptTemplate` with example question → Cypher pairs improves query generation; `exclude_types=["Genre"]` hides node types from the schema.

Graph Q&A suits questions about **relationships and aggregations** ("which actors worked in both comedy and action?") that chunk retrieval handles poorly.

> **Security note:** the bootcamp's graph notebooks contain hardcoded Neo4j passwords, and other notebooks contain hardcoded Tavily, AstraDB and PageIndex keys. They are not copied here; load credentials from environment variables and rotate any key that was committed.

## Practice

- [ ] Load PDF, DOCX, CSV, JSON and SQLite data into `Document`s with useful metadata.
- [ ] Implement threshold semantic chunking and compare with recursive splitting.
- [ ] Build CLIP-based multimodal RAG over a PDF with images.
- [ ] Add a semantic cache in front of a RAG chain and measure hit rate and latency.
- [ ] Ask relationship questions over Neo4j with `GraphCypherQAChain` and few-shot examples.

**Next:** [LangGraph RAG Architectures & LangSmith Evaluation](../04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md) · [Important Questions §18](../IMPORTANT-QUESTIONS.md#18-rag-bootcamp-important-rag-concepts-langgraph-rag--langsmith-answered)

## 8. Complex PDF Parsing and Multimodal Retrieval (Bootcamp-Inspired Starters)

Inspired by Sunny Savita's bootcamp parsing and multimodal RAG classes. The code in this repo is original; the source folders are linked for reference.

- [Starter 12 — PDF parsing for RAG](../starter-templates/12_pdf_parsing_for_rag.py): extracts text blocks, tables as Markdown, and image locations with PyMuPDF, keeps `source`, `page` and `content_type`, and runs OCR with Tesseract only on pages that have no text layer. `--self-test` builds a small sample PDF, including an image-only page, and checks each step. Docling is optional (`--docling`).
- [Starter 14 — multimodal RAG with local Qdrant](../starter-templates/14_multimodal_qdrant_rag.py): stores text, table and image-caption records in one in-memory Qdrant collection, searches with `query_points`, filters by `tenant_id` inside the query, can filter by `content_type`, and replaces a document's points when it is re-ingested.

Source folders: [Class 30 — data parsing](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-30-Data-Parsing-for-RAG), [Class 32 — parsing extended (Docling, LlamaParse)](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-32-18-July-2026-Data-Parsing-Extended), [Class 35 — chunking](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-35-26-July-2026-Chuking-Retriever), [Class 39 — multimodal RAG project (final)](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-39-16-Aug-2026-MM-RAG-Project-Final). Class 38 is an earlier, incomplete snapshot of the same project. [Assignment-05](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Assignment-05-RAG-MMRAG) is a design brief for turning that prototype into a multi-tenant production system, not code.

LlamaParse is a hosted service and needs a Llama Cloud account; prefer local parsers unless you need it.
