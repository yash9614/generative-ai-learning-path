# Hybrid RAG example

One script that searches a small built-in corpus with BM25 and vector similarity, fuses the rankings with reciprocal rank fusion, reranks the candidates, and prints an answer with citations.

```bash
uv run --extra core --extra rag python examples/hybrid-rag/hybrid_rag.py
make run-rag
```

`LLM_PROVIDER` defaults to `offline`. Offline mode uses hashed bag-of-words vectors and an extractive answer, so it needs no key and no model download. `local` uses sentence-transformers and a cross-encoder. `groq` and `openai` also generate the answer with the model named by `GROQ_MODEL` or `OPENAI_MODEL`.

## Expected offline output

```text
Provider: offline
Query: How long does a refund take to reach my payment method?
BM25 top 5: refunds-1, refunds-2, shipping-1, shipping-2, account-1
Vector top 5: refunds-1, refunds-2, shipping-1, shipping-2, account-1
Fused (RRF): refunds-1, refunds-2, shipping-1, shipping-2, account-1
Reranked:
  0.600  [refunds-1] refund-policy.md
  0.200  [refunds-2] refund-policy.md
  0.000  [shipping-1] shipping.md
Answer: Refunds are issued to the original payment method within 5 business days after the returned item is received. [refunds-1]
Citations:
  [refunds-1] refund-policy.md: Customers can request a refund within 30 days of delivery. Refunds are issued to the original payment method within 5 business days after the returned item is received.
  [refunds-2] refund-policy.md: Digital gift cards and downloadable software cannot be refunded once the code has been revealed.
  [shipping-1] shipping.md: Standard shipping takes 3 to 5 business days. Express shipping arrives the next business day for orders placed before 2 pm.
```

The offline reranker is term overlap, not a cross-encoder. Use it to see the pipeline, then switch provider to compare a real reranker.

Related: [Production RAG guide](../../03-RAG-Systems/PRODUCTION-RAG-GUIDE.md) · [Project 3 starter](../../projects/03-document-qa-rag/README.md)
