# LangChain Retrieval Patterns: External Retrievers, Fusion, Reranking, Query Transforms & Local RAG

> Combined from:
> - [sourangshupal/genai-langchain-tutorials](https://github.com/sourangshupal/genai-langchain-tutorials) — `05_Vector_Stores`, `08_External_Index_Retrievers`, `02_fusion_retrieval`, `03_reranking`, `04_query_transformations`, `simple_rag_langchain`, `local_rag_ollama`, `RAGAS_Metrics_Deep_Dive`, `RAG_Evaluation_with_Ragas`.
> - [telusko-aliens/agentic-ai-engineering-with-python](https://github.com/telusko-aliens/agentic-ai-engineering-with-python) — `RAG Fundamentals and Production Techniques 27-09-2026`, `RAG Evaluation and Production Techniques 03-10-2026`.
> - [yash9614/agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path) — RAG fundamentals, production RAG and LangChain retriever guides.

## Safe by default

For optional project 26: apply these checks when extending the guide.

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

Complements [Production RAG Guide](PRODUCTION-RAG-GUIDE.md), [Vector Stores, LlamaIndex & RAG Apps](VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md) and [Vector DB & LlamaIndex Deep Dive](VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md). It focuses on LangChain retriever APIs and the retrieval-quality techniques shown in the tutorials. Loaders, splitters and the LCEL RAG chain are in [LangChain 1.0 Runnables, Loaders & Splitters](../02-LangChain-Basics/LANGCHAIN-1-RUNNABLES-LOADERS-AND-SPLITTERS.md).

## 1. Vector stores and FAISS safety

| Store | Strengths | Limits |
|-------|-----------|--------|
| `InMemoryVectorStore` | Simplest, good for demos and tests | Lost when the process ends |
| **FAISS** | Fast local similarity search; can be saved to disk | Limited filtering; loading unpickles data |
| **Chroma** | Easy persistence with `persist_directory`, metadata filtering | Local/embedded use |

```python
vectorstore.save_local("faiss_index")
vectorstore = FAISS.load_local("faiss_index", embeddings,
                              allow_dangerous_deserialization=True)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})
docs = retriever.invoke("What is RAG?")   # LangChain 1.0+: use invoke, not get_relevant_documents
```

`allow_dangerous_deserialization=True` is required because the saved docstore is loaded with **pickle**, and unpickling can execute code if the file is malicious. Only load indexes you created or trust.

## 2. External index retrievers

Retrievers are Runnables that take a query and return documents. External retrievers query **outside sources** instead of your own vector store.

| Retriever | Source | Good for | Limits |
|-----------|--------|----------|--------|
| `ArxivRetriever` | arXiv papers | Academic and research questions | Papers/abstracts only; API latency |
| `WikipediaRetriever` | Wikipedia | General knowledge, definitions | May be outdated; `lang` for other languages |
| `TavilySearchAPIRetriever` | Web search | Current events, recent info | Needs `TAVILY_API_KEY`; cost per call |

```python
from langchain_community.retrievers import WikipediaRetriever

wiki = WikipediaRetriever(top_k_results=2)
rag_chain = (
    {"context": wiki | format_docs, "question": RunnablePassthrough()}
    | prompt | llm | StrOutputParser()
)
```

### Multi-source RAG

```python
from langchain_core.runnables import RunnableParallel, RunnableLambda

multi = RunnableParallel(wiki=wiki, arxiv=arxiv) | RunnableLambda(merge_docs)
multi_rag_chain = (
    {"context": multi | format_docs, "question": RunnablePassthrough()}
    | prompt | llm | StrOutputParser()
)
```

```mermaid
flowchart LR
    Q[Question] --> P{"RunnableParallel"}
    P --> W[Wikipedia retriever]
    P --> X[arXiv retriever]
    P --> V[Private vector store retriever]
    W --> M[merge_docs + dedupe]
    X --> M
    V --> M
    M --> PR[Prompt with question]
    PR --> L[LLM]
    L --> A[Answer with sources]
```

Best practices from the tutorial:

- Handle external API errors gracefully; limit the number of documents.
- Cache repeated queries; keep source attribution in answers.
- Combine external retrievers (general knowledge) with vector-store retrievers (your private data).
- Deduplicate merged results; sources may contradict each other.
- Treat retrieved web content as untrusted — it can contain prompt injection.
- Agents can use these retrievers as **tools** and decide when to search.

## 3. Fusion retrieval: keyword + semantic

The fusion notebook builds a BM25 keyword index and a vector store, retrieves from both, and combines the results.

- **Score-based fusion (reference):** normalize BM25 and vector scores with min-max to a common scale, then combine with a weight `alpha` (keyword vs semantic).
- **Reciprocal Rank Fusion (RRF):** combine by **rank**: $\text{RRF}(d) = \sum_i \frac{1}{k + \text{rank}_i(d)}$ with $k = 60$.

| | Score-based fusion | RRF |
|--|--------------------|-----|
| Needs score normalization | Yes | No |
| Sensitive to outliers / candidate count | Yes (min-max depends on the result set) | No |
| Keeps score magnitude | Yes | No, ranks only |
| Tuning | `alpha` | `k` |

LangChain's `EnsembleRetriever` (now in `langchain_classic`) combines several retrievers with weighted RRF, for example BM25 + dense.

To improve both keyword and vector search by adding document context to each chunk, see [Contextual Retrieval and Late Chunking](CONTEXTUAL-RETRIEVAL-AND-LATE-CHUNKING.md).

## 4. Reranking

Retrieve a broad candidate set cheaply, then rerank precisely.

| Method | How | Pros | Cons |
|--------|-----|------|------|
| **LLM reranker** | Ask an LLM to rate each document's relevance (structured `relevance_score`) | Flexible, no extra model | Slower, cost per document, scores can vary |
| **Cross-encoder** | Score `(query, document)` pairs together | Fast at scale, consistent | Needs a suitable model |

The reference wraps its reranker in a custom `BaseRetriever` so it can be used inside a chain.

## 5. Query transformations

| Technique | Idea | Helps when |
|-----------|------|------------|
| **Query rewriting** | Reformulate a vague or noisy query | Poorly worded questions |
| **Step-back prompting** | Ask a broader question for background context | Specific questions needing general context |
| **Sub-query decomposition** | Split a multi-part question into simpler queries and combine results | Complex, multi-hop questions |
| **Multi-query** | Generate several phrasings and union results | Wording mismatch |
| **HyDE** | Generate a hypothetical answer and embed it as the query | Short queries far from document wording |

Each adds at least one LLM call (latency and cost). The reference implements rewriting, step-back and decomposition with the legacy `LLMChain`; in modern LangChain use `prompt | llm`.

## 6. Local RAG with Ollama

`local_rag_ollama.ipynb`: PDF → split → **Ollama embeddings** (`nomic-embed-text` or `embeddinggemma`) → **Chroma** with `persist_directory` → retriever → **`ChatOllama`** (`gemma3:1b`) → LCEL RAG chain, plus an embedding-model comparison. Local RAG keeps data on your machine, at the cost of running and tuning local models. See also [Voice Agents & Local LLM Serving](../05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md).

## 7. RAGAS evaluation

| Metric | Measures | Computed from |
|--------|----------|---------------|
| **Faithfulness** | Answer claims supported by retrieved context | Extract claims → verify against context → supported fraction |
| **Answer relevancy** | Answer addresses the question | Generate questions from the answer → similarity to the original question |
| **Context precision** | Relevant chunks ranked near the top | Relevance of retrieved chunks, weighted by rank |
| **Context recall** | Needed information was retrieved | Reference answer claims found in context |

An answer can be faithful but irrelevant, or relevant but unfaithful. Use retrieval metrics to tell retrieval failures from generation failures.

## Practice

- [ ] Build a Wikipedia-backed RAG chain, then a multi-source chain with `RunnableParallel`.
- [ ] Compare BM25, dense and fused retrieval on keyword-heavy queries.
- [ ] Add cross-encoder reranking and measure the change in top-3 relevance.
- [ ] Try step-back and decomposition on a multi-part question.
- [ ] Run local RAG with Ollama.

**Next:** [LangChain Agents & Middleware](../04-Agents-and-LangGraph/LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md) · [Important Questions §16](../IMPORTANT-QUESTIONS.md#16-langchain-10-runnables-retrieval--agents-cross-repo)
