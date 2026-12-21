# Krish Naik Ultimate RAG Bootcamp Guide

Structured learning path based on the **Ultimate RAG Bootcamp Using LangChain, LangGraph & LangSmith** materials.

This guide organizes the bootcamp topics into a clear progression and links to the detailed notes already in this repo.

**Source materials:** Krish Naik RAG Bootcamp (LangChain + LangGraph + LangSmith)

---

## Learning Path Overview

```mermaid
flowchart TD
    A[1. Data Ingestion & Parsing] --> B[2. Chunking Strategies]
    B --> C[3. Embeddings & Vector Stores]
    C --> D[4. Retrieval Techniques]
    D --> E[5. Query Transformation]
    E --> F[6. Advanced RAG Patterns]
    F --> G[7. Agentic & LangGraph RAG]
    G --> H[8. Evaluation with LangSmith]
    H --> I[9. Production Patterns]
```

---

## 1. Data Ingestion & Parsing

**Bootcamp folder:** `0-DataIngestParsing/`

| Source | Key Notebooks / Approaches |
|--------|----------------------------|
| Text | `TextLoader`, `DirectoryLoader` |
| PDF | `PyPDFLoader`, `PyMuPDFLoader` |
| Word | `Docx2txtLoader`, `UnstructuredWordDocumentLoader` |
| CSV / Excel | `CSVLoader`, pandas + custom Document creation |
| JSON / JSONL | `JSONLoader` with jq schema |
| SQL | Custom SQL → Document conversion |

**Key idea:** Every source becomes LangChain `Document` objects with useful `metadata` (source, page, row, etc.) for citations and filtering.

→ Detailed notes: [RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md](RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md#1-data-ingestion-and-parsing-0-dataingestparsing)

---

## 2. Chunking Strategies

| Strategy | When to use | Bootcamp reference |
|----------|-------------|--------------------|
| Recursive Character Text Splitter | Default, good balance | Most notebooks |
| Semantic / Threshold Chunking | Topic-aware chunks | `1-semantichunking.ipynb` |
| Parent-Child / Contextual | Better context preservation | Covered in production notes |

**Semantic chunking idea:** Embed sentences, group consecutive sentences while similarity stays above a threshold.

→ Details: [Semantic chunking section](RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md#2-semantic-chunking)

---

## 3. Embeddings & Vector Stores

**Covered in bootcamp:**
- FAISS (local, save/load)
- Chroma
- Pinecone
- AstraDB
- In-memory vector store

**Important patterns:**
- `.as_retriever(search_type="similarity", search_kwargs={"k": 4})`
- MMR for diversity (`search_type="mmr"`)
- Metadata filtering

→ Related: [VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md](VECTOR-STORES-LLAMAINDEX-AND-RAG-APPS.md), [VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md](VECTOR-DB-AND-LLAMAINDEX-DEEP-DIVE.md)

---

## 4. Retrieval Techniques

| Technique | Purpose | Bootcamp reference |
|-----------|---------|--------------------|
| Dense retrieval | Semantic similarity | Most notebooks |
| Sparse (BM25) | Keyword matching | `1-densesparse.ipynb` |
| Hybrid + Ensemble | Combine dense + sparse | `EnsembleRetriever` |
| MMR | Diversity | `3-mmr.ipynb` |
| Reranking | Cross-encoder or LLM reordering | `2-reranking.ipynb` |

→ Covered in: [LANGCHAIN-RETRIEVAL-PATTERNS.md](LANGCHAIN-RETRIEVAL-PATTERNS.md) and [PRODUCTION-RAG-GUIDE.md](PRODUCTION-RAG-GUIDE.md)

---

## 5. Query Transformation Techniques

| Technique | Idea | Bootcamp reference |
|-----------|------|--------------------|
| Query Expansion | Generate related queries | `1-queryexpansion.ipynb` |
| Query Decomposition | Break complex query into sub-queries | `2-querydecomposition.ipynb` |
| HyDE | Generate hypothetical answer, then embed it | `3-HyDE.ipynb` |
| Step-back prompting | Ask a higher-level question first | Covered in retrieval patterns |

These improve retrieval quality before the main search.

---

## 6. Advanced RAG Patterns

| Pattern | What it does | Bootcamp reference |
|---------|--------------|--------------------|
| Corrective RAG | Check if retrieved docs are relevant; rewrite query if not | `2-CorrectiveRAG.ipynb` |
| Adaptive RAG | Route between different retrieval strategies | `4-AdaptiveRAG.ipynb` |
| Self-reflection | Critique and improve the answer | `4-Selfreflection.ipynb` |
| Iterative Retrieval | Retrieve → reason → retrieve again | `6-Iterativeretrieval.ipynb` |
| Multimodal RAG | Text + images using CLIP | `1-multimodalopenai.ipynb` |
| PageIndex (vectorless) | LLM reasons over document tree | PageIndex notebook |
| Cache-Augmented Generation | Semantic cache in front of RAG | `cache_augment_generation.ipynb` |

→ Multimodal, PageIndex, CAG details: [RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md](RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md)

---

## 7. Agentic & LangGraph RAG

The bootcamp moves from chains to **LangGraph** for more control:

- Agentic RAG (decide whether to retrieve)
- Corrective RAG as a graph
- Adaptive routing
- Multi-agent RAG
- ReAct-style agents with tools
- Memory and conversation state

**Key notebooks:**
- `1-agenticrag.ipynb`
- `5-ChainsLangGraph.ipynb`
- `7-ReActAgents.ipynb`
- `8-multiagent.ipynb`
- End-to-end project structure in `endtoendproject/`

→ Detailed notes: [LangGraph RAG Architectures & LangSmith Evaluation](../04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md)

---

## 8. Evaluation with LangSmith

- Tracing RAG pipelines
- Evaluating retrieval quality and answer quality
- RAGAS-style metrics (Faithfulness, Answer Relevancy, Context Precision/Recall)
- LLM-as-judge patterns

→ See the LangGraph + LangSmith notes linked above.

---

## 9. Recommended Practice Order

1. Build a basic RAG pipeline (load → split → embed → retrieve → generate)
2. Add semantic chunking and compare with recursive splitting
3. Implement hybrid retrieval (dense + BM25)
4. Add query expansion or HyDE
5. Add a reranker
6. Implement Corrective RAG or Adaptive RAG with LangGraph
7. Add evaluation (even a simple LLM-as-judge)
8. Explore multimodal or graph-based retrieval

---

## Quick Reference: Bootcamp Notebook Map

| Topic | Notebook |
|-------|----------|
| Data ingestion | `0-DataIngestParsing/1-dataingestion.ipynb` |
| PDF parsing | `0-DataIngestParsing/2-dataparsingpdf.ipynb` |
| Semantic chunking | `1-semantichunking.ipynb` |
| Dense + Sparse | `1-densesparse.ipynb` |
| Query expansion | `1-queryexpansion.ipynb` |
| Query decomposition | `2-querydecomposition.ipynb` |
| HyDE | `3-HyDE.ipynb` |
| MMR | `3-mmr.ipynb` |
| Reranking | `2-reranking.ipynb` |
| Corrective RAG | `2-CorrectiveRAG.ipynb` |
| Adaptive RAG | `4-AdaptiveRAG.ipynb` |
| Multimodal | `1-multimodalopenai.ipynb` |
| Agentic RAG | `1-agenticrag.ipynb` |
| Multi-agent | `8-multiagent.ipynb` |

---

**Next recommended files in this repo:**
- [PRODUCTION-RAG-GUIDE.md](PRODUCTION-RAG-GUIDE.md)
- [LANGCHAIN-RETRIEVAL-PATTERNS.md](LANGCHAIN-RETRIEVAL-PATTERNS.md)
- [RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md](RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md)
- [../04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md](../04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md)
