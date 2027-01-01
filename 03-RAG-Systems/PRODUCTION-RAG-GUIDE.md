# Production RAG Guide

> **Eval numbers:** this repo contains no measured evaluation results yet. Any scores or thresholds shown are illustrative examples; real numbers come from running and evaluating [Project 1](../MUST-DO-PROJECTS.md#3-document-qa--rag-pipeline-production-path) (see its "Results: to be filled from Project 1" table).

**Level 1 (starter):** See [SIMPLE-RAG-PROJECT-GUIDE.md](SIMPLE-RAG-PROJECT-GUIDE.md) for a minimal load → chunk → embed → retrieve → generate flow with citations.

**Level 2 (production):** This guide covers hybrid retrieval, reranking, evaluation with numbers, and operational practices that differentiate a real system from a demo.

---

## Why Naive RAG Fails

| Problem | Symptom | Fix |
|---------|---------|-----|
| Vocabulary mismatch | Right doc exists but not retrieved | Query rewrite + hybrid search |
| Irrelevant context | Noise in the prompt | Reranking + metadata filters |
| Broken chunks | Meaning split across boundaries | Recursive / structure-aware chunking + overlap |
| No quality signal | You don't know if it's working | Hit@K + LLM-as-judge |
| Unstable updates | Duplicate or missing chunks | Deterministic chunk IDs |

## Production Pipeline

```text
User Query
   ↓
Query Rewrite / Expansion
   ↓
Hybrid Retrieval (dense + BM25)
   ↓
Metadata Filtering
   ↓
Reranking (cross-encoder)
   ↓
Context Optimization + Citations
   ↓
LLM Generation
   ↓
Evaluation / Logging / Guardrails
```

---

## 1. Hybrid Search (Dense + BM25 + RRF)

- **Dense retrieval** finds chunks with similar meaning.
- **BM25** finds chunks with exact keyword matches.
- **Reciprocal Rank Fusion (RRF)** combines the two ranked lists:

```python
score[doc] += 1 / (k + rank)   # k usually 60
```

RRF is robust when the retrievers disagree. Hybrid + RRF can improve recall over pure dense on mixed keyword/semantic queries, but the size of the gain depends on your data — measure it on your own golden set rather than quoting a figure (real results come from Project 1).

## 2. Reranking

Retrieve 20–50 candidates with hybrid search, then re-score them with a cross-encoder (e.g. `BAAI/bge-reranker-v2-m3`) and keep the top 5.

Cross-encoders are slower but more accurate because they see the query and document together. The typical pattern is:

- Fast first-stage retrieval (hybrid) → high recall
- Slower reranker → higher precision in the final context

## 3. Evaluation with Numbers

Build a golden set of 30–50 questions with known relevant chunks.

**Retrieval metrics:**
- Hit@5: fraction of questions where at least one relevant chunk is in the top 5
- MRR: average of 1/rank of the first relevant chunk

**Generation metrics (RAGAS or LLM-as-judge):**
- Faithfulness: is the answer supported by the context?
- Answer Relevancy: does it address the question?

Track these before and after adding hybrid search or a reranker so you can show improvement.

Illustrative interview template (not a measured result — fill in your own numbers from Project 1 before saying it):  
“Adding hybrid search and a reranker raised Hit@5 from [baseline] to [after] on our [N]-question golden set.”  
Until you have measured it, say instead: “I compare Hit@5 before and after each change on a golden set.”

## 4. Other Production Practices

- **Stable chunk IDs:** `sha256(source | position | content)` so re-indexing updates instead of duplicating.
- **Metadata filters:** department, status, version, date.
- **Citations:** include source and page in the context and instruct the model to cite them.
- **Query rewriting:** turn vague user questions into clearer search queries before retrieval.

## 5. Upgrade Path

1. Level 1: basic RAG with citations ([SIMPLE-RAG-PROJECT-GUIDE.md](SIMPLE-RAG-PROJECT-GUIDE.md))
2. Add stable IDs + metadata
3. Add hybrid search + RRF
4. Add cross-encoder reranking
5. Build a 30–50 question golden set and measure Hit@5 + Faithfulness
6. Add query rewriting if needed

This progression is what interviewers want to hear for production RAG roles.

---

## Interview Framing

- “How do you improve retrieval quality?” → Hybrid + RRF + reranking + query rewrite
- “How do you know your RAG is working?” → Golden set + Hit@K + Faithfulness
- “How do you keep the index fresh?” → Stable IDs + incremental upserts
- “How do you reduce hallucinations?” → Better retrieval + citations + groundedness checks
---

## 6. Chunking in Production

| Strategy | Use when | Watch out |
|----------|----------|-----------|
| Recursive character splitting (e.g. 500–1000 chars, 10–20% overlap) | Good default for prose | Tune size per document type |
| Structure-aware (Markdown headers, HTML, code) | Documents have clear structure | Needs parsers that keep structure |
| Semantic chunking | Topic boundaries matter | Extra embedding cost; variable sizes |
| Parent-child (small chunks for search, larger parent returned) | Precise retrieval but need context | More storage and bookkeeping |

Chunk size trade-off: small chunks retrieve precisely but lose context; large chunks keep context but dilute embeddings and waste prompt tokens. Measure with the golden set instead of guessing.

## 7. Citations You Can Trust

1. Keep `source`, `page` and section in chunk metadata at ingestion.
2. Label each chunk in the prompt, e.g. `[handbook.pdf, page 4]`.
3. Instruct: "cite the sources you used; if the context does not contain the answer, say you don't know."
4. Return the retrieved documents alongside the answer (the LCEL retrieval chain in [starter 01](../starter-templates/01_rag_chroma_citations.py) returns `answer` and `context`).
5. Optionally verify that cited sources were actually retrieved.

## 8. Caching

| Cache | Key | Benefit | Invalidation |
|-------|-----|---------|--------------|
| Embedding cache | hash(model + chunk text) | Faster, cheaper re-indexing | Model change |
| Retrieval cache | normalized query + filters + index version | Lower latency | Index updates |
| Answer / semantic cache | query embedding similarity (+ tenant, permissions) | Saves LLM calls for repeated questions | TTL, index version, permission changes |

Never share cached answers across users with different permissions.

## 9. Evaluation Gates

```mermaid
flowchart LR
    C[Change: prompt / chunking / retriever / model] --> E[Run golden set]
    E --> G{All gates pass?}
    G -->|yes| D[Deploy]
    G -->|no| F[Inspect failures, fix] --> C
    D --> M[Online evals + monitoring] --> C
```

| Gate | Metric | Example rule |
|------|--------|--------------|
| Retrieval | Hit@5, MRR, context recall | Block release if Hit@5 drops > 2 points vs baseline |
| Generation | Faithfulness, answer relevancy, correctness | Block if faithfulness drops below target |
| Safety | Prompt-injection test cases, PII leakage | Block on any failure of critical cases |
| Operations | P95 latency, cost per query | Warn/block on budget breach |

Run gates in CI on every change to prompts, chunking, embeddings, retriever settings or models.

## 10. Failure Modes and Debugging

| Symptom | Likely cause | Check / fix |
|---------|--------------|-------------|
| Answer wrong but document exists | Retrieval miss | Inspect top-k; try hybrid, query rewrite, chunking change |
| Right chunks retrieved, wrong answer | Generation ignores context | Stronger grounding prompt, rerank to reduce noise, better model |
| Answer cites wrong page | Metadata lost during splitting | Use `split_documents` so metadata is kept |
| Good offline, bad in production | Distribution shift, stale index | Online evals, monitor queries, refresh pipeline |
| Duplicated answers after re-index | Non-deterministic IDs | Stable chunk IDs and upserts |
| Slow responses | Large k, reranker, long prompts | Cache, reduce k after rerank, stream tokens |
| Leaked restricted content | Missing permission filters | Filter by ACL metadata at retrieval time |

## 11. Production Checklist

- [ ] Deterministic ingestion with stable IDs and metadata
- [ ] Chunking tuned and measured on a golden set
- [ ] Hybrid retrieval + reranking evaluated against dense-only baseline
- [ ] Citations returned and verified
- [ ] Access control filters applied during retrieval
- [ ] Caching with tenant-aware keys
- [ ] Evaluation gates in CI; tracing and monitoring in production
- [ ] Guardrails for prompt injection in retrieved documents
- [ ] Deployment as an API (see [FastAPI Deployment with Docker](../05-Advanced-Projects/FASTAPI-DEPLOYMENT-DOCKER.md))


## 12. Ingestion and Parsing Before Retrieval

Retrieval quality is limited by what ingestion stored. Before tuning hybrid search or reranking, check that parsing kept the content and its metadata.

| Document content | Parsing approach | Keep in metadata |
|------------------|------------------|------------------|
| Digital PDF text | PyMuPDF or pdfplumber text extraction | source, page, bounding box |
| Tables | Table detection, stored as Markdown or structured rows | source, page, `content_type=table` |
| Scanned pages or images of text | OCR (for example Tesseract) only when no text layer exists | source, page, `method=ocr` |
| Figures and charts | Store the image and a caption generated at ingestion | source, page, image path, `content_type=image` |
| Complex layouts | A layout-aware parser such as Docling (optional) | headings and section path |

Practices:
1. Store `content_type` so retrieval can filter or boost tables and images.
2. Do not index the same table twice, once as table text and once as plain text.
3. Use stable document IDs and replace a document's chunks on re-ingestion instead of appending duplicates.
4. Apply tenant and permission filters inside the retrieval query.
5. Evaluate parsing changes with the same golden set used for retrieval.

Hands-on: [Starter 12 — PDF parsing for RAG](../starter-templates/12_pdf_parsing_for_rag.py) and [Starter 14 — multimodal Qdrant retrieval](../starter-templates/14_multimodal_qdrant_rag.py). Reference classes: [Class 30](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-30-Data-Parsing-for-RAG) and [Class 32](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-32-18-July-2026-Data-Parsing-Extended) of Sunny Savita's bootcamp.
