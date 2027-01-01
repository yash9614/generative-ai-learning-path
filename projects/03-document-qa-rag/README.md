# Project 3 — Document Q&A / RAG

Starter for [must-do project 3](../../MUST-DO-PROJECTS.md#3-document-qa--rag-pipeline-production-path). The working hybrid pipeline is the shared [hybrid RAG example](../../examples/hybrid-rag/hybrid_rag.py): BM25 plus vectors, reciprocal rank fusion, reranking and citations. [Starter 01](../../starter-templates/01_rag_chroma_citations.py) is the earlier Chroma RAG with citations, and [starter 14](../../starter-templates/14_multimodal_qdrant_rag.py) covers local Qdrant.

```bash
uv run --extra core --extra rag python examples/hybrid-rag/hybrid_rag.py
uv run --extra multimodal python starter-templates/14_multimodal_qdrant_rag.py --self-test
```

Expected offline output is in the [hybrid RAG README](../../examples/hybrid-rag/README.md#expected-offline-output).

## Optional Qdrant

[docker-compose.yml](docker-compose.yml) starts Qdrant if you move the vector index out of the script. The example keeps vectors in memory.

```bash
docker compose -f projects/03-document-qa-rag/docker-compose.yml up -d
```

## What to measure

Use your own question set. Do not copy example numbers from the guides.

| Metric | What it tells you |
|--------|-------------------|
| Hit@K | Whether a relevant chunk appears in the top K |
| MRR | How high the first relevant chunk is ranked |
| Faithfulness | Whether the answer is supported by the retrieved chunks |
| Answer relevance | Whether the answer addresses the question |
| Latency | Time to retrieve and answer |
| Cost | Tokens or hosted calls per question |
