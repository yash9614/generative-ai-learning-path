# RAG Learning Path: One Route Through the RAG Guides

> Stage 03 has several RAG guides written at different times, with overlapping coverage of Chroma, FAISS and Pinecone. This page orders them into **one path**, marks overlaps, and points to the production topics (pgvector, evaluation, deployment). Nothing was moved or deleted.

## Recommended order

| Step | Guide | Focus | Overlaps / notes |
|------|-------|-------|------------------|
| 1 | [SIMPLE-RAG-PROJECT-GUIDE.md](SIMPLE-RAG-PROJECT-GUIDE.md) | Minimal end-to-end RAG with LCEL and citations | Start here |
| 2 | [VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md](VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md) | Chroma, Pinecone, Weaviate demos, RAG chain, Streamlit apps, LlamaIndex intro | Overlaps steps 3–4 on vector stores |
| 3 | [VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md](VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md) | Vector DB operations, LlamaIndex internals | Deeper pass over step 2 |
| 4 | [PGVECTOR-GUIDE.md](PGVECTOR-GUIDE.md) | pgvector with `langchain-postgres`, HNSW/IVFFlat, hybrid tsvector search | New; target-role database |
| 5 | [QDRANT-RAG-AND-ASYNC-QUEUE.md](QDRANT-RAG-AND-ASYNC-QUEUE.md) | Qdrant RAG with citations, FastAPI + RQ queued ingestion | Queued architecture |
| 6 | [LANGCHAIN-RETRIEVAL-PATTERNS.md](LANGCHAIN-RETRIEVAL-PATTERNS.md) | Retrievers, fusion/RRF, reranking, query transforms, RAGAS mentions | Overlaps step 8 on retrieval |
| 7 | [RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md](RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md) | Ingestion, semantic chunking, multimodal, PageIndex, CAG, graph Q&A | Ingestion depth |
| 8 | [KRISH-NAIK-RAG-BOOTCAMP-GUIDE.md](KRISH-NAIK-RAG-BOOTCAMP-GUIDE.md) | Full bootcamp curriculum map | Index over bootcamp topics; overlaps steps 6–7 |
| 9 | [PRODUCTION-RAG-GUIDE.md](PRODUCTION-RAG-GUIDE.md) | Hybrid + rerank, chunking, citations, caching, eval gates, failure modes | Most important for production roles |
| 10 | [LANGSMITH-AND-RAGAS-EVALUATION.md](LANGSMITH-AND-RAGAS-EVALUATION.md) | Tracing, datasets, offline/online evals, prompt hub, RAGAS metrics | New |
| 11 | [LangGraph RAG Architectures & LangSmith Evaluation](../04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md) | Corrective / adaptive / agentic RAG | Stage 04 |
| 12 | [FastAPI Deployment with Docker](../05-Advanced-Projects/FASTAPI-DEPLOYMENT-DOCKER.md) | Dockerfile + compose (app + pgvector) | New |

```mermaid
flowchart LR
    A[1 Simple RAG] --> B[2-3 Vector stores and LlamaIndex] --> C[4 pgvector] --> D[5 Qdrant + queue]
    D --> E[6-8 Retrieval, ingestion, bootcamp map] --> F[9 Production RAG] --> G[10 Evaluation] --> H[11 LangGraph RAG] --> I[12 Deployment]
```

**Optional after step 6:** read [Contextual Retrieval and Late Chunking](CONTEXTUAL-RETRIEVAL-AND-LATE-CHUNKING.md) to see how to preserve document context when indexing chunks, then compare the techniques with the evaluation steps below.

## If you only have a weekend

1. Step 1 (simple RAG) → 2. Step 4 (pgvector) → 3. Step 9 (production RAG) → 4. Step 10 (evaluation) → 5. Step 12 (deployment).

## Code to practise on

- [Starter 01 — LCEL RAG with Chroma and citations](../starter-templates/01_rag_chroma_citations.py) (LangChain 1.x compatible, Groq by default)
- [Starter 02 — FastAPI PDF → Q&A → CSV](../starter-templates/02_fastapi_pdf_qa_csv.py)
- [Starter 05 — LlamaIndex persisted query engine](../starter-templates/05_llamaindex_persisted_query_engine.py)
- [Import smoke test](../starter-templates/smoke_test_imports.py)

**Back to:** [03-RAG-Systems](README.md) · [Main README](../README.md)

