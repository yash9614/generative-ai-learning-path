# Production RAG Guide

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

RRF is robust when the retrievers disagree. In practice, hybrid + RRF often improves Hit@5 by 5–15 points over pure dense on mixed keyword/semantic queries.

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

Example interview line:  
“Adding hybrid search and a reranker raised Hit@5 from 0.72 to 0.89 on our 40-question golden set.”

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
