# pgvector: RAG on PostgreSQL with `langchain-postgres`

> pgvector is the vector database used by the target-role production stack (see [INTERVIEW-MUST-ANSWERS.md](../INTERVIEW-MUST-ANSWERS.md), question 32, and [DIAGRAMS-TARGET-ROLES.md](../DIAGRAMS-TARGET-ROLES.md#7-production-deployment-corrected)). This guide shows how to run it, index it, filter by metadata, and combine vector search with Postgres full-text search.

Verified with PostgreSQL 17 + pgvector 0.8.0 and `langchain-postgres==0.0.19`.

---

## 1. Why pgvector?

| Advantage | Detail |
|-----------|--------|
| One database | Keep app data, metadata and embeddings in the same Postgres; join and filter with SQL |
| Transactions & backups | Reuse existing Postgres operations, access control and tooling |
| Hybrid search | Combine vector similarity with full-text search (`tsvector`) in one query |
| Good enough scale | Suitable for many production workloads; dedicated vector DBs may win at very large scale or specialized features |

## 2. Start Postgres with pgvector

```bash
docker run --name pgvector -e POSTGRES_PASSWORD=postgres -p 5432:5432 -d pgvector/pgvector:pg17
```

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

## 3. Store and Query with `PGVector`

```python
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector

CONNECTION = "postgresql+psycopg://postgres@localhost:5432/postgres"

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

store = PGVector(
    embeddings=embeddings,
    collection_name="learning_docs",
    connection=CONNECTION,
    use_jsonb=True,
    embedding_length=384,   # fixes vector dimension so HNSW/IVFFlat indexes can be built
)
store.delete_collection()
store.create_collection()

docs = [
    Document(page_content="LangGraph checkpointing saves graph state per thread.", metadata={"topic": "langgraph"}),
    Document(page_content="pgvector adds vector similarity search to PostgreSQL.", metadata={"topic": "db"}),
    Document(page_content="Refunds above 500 need manager approval.", metadata={"topic": "policy"}),
]
store.add_documents(docs)

for doc, score in store.similarity_search_with_score("how do I store embeddings in postgres?", k=2):
    print(round(score, 3), doc.metadata["topic"], "|", doc.page_content)

hits = store.similarity_search("state", k=3, filter={"topic": {"$eq": "langgraph"}})  # metadata filter
print("filtered:", [d.metadata["topic"] for d in hits])
```

- Connection strings use the SQLAlchemy driver form `postgresql+psycopg://user:password@host:5432/db`.
- `PGVector` creates `langchain_pg_collection` and `langchain_pg_embedding` (columns include `embedding vector`, `document`, `cmetadata jsonb`).
- Set `embedding_length` to your embedding dimension (384 for `all-MiniLM-L6-v2`) so the column is `vector(384)`. Without dimensions, pgvector refuses to build HNSW/IVFFlat indexes ("column does not have dimensions").
- Metadata filters use operators such as `{"topic": {"$eq": "langgraph"}}`.

## 4. Indexes: HNSW vs IVFFlat

| Index | Build | Query | Notes |
|-------|-------|-------|-------|
| Exact (no index) | none | Slow on large tables | 100% recall |
| **HNSW** | Slower, more memory | Fast, high recall | Good default |
| **IVFFlat** | Faster, less memory | Needs tuning (`probes`) | Build **after** data is loaded; low recall if built on little data |

```sql
-- cosine distance operator class matches distance_strategy=COSINE (the PGVector default)
CREATE INDEX IF NOT EXISTS langchain_pg_embedding_hnsw
    ON langchain_pg_embedding USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS langchain_pg_embedding_ivf
    ON langchain_pg_embedding USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
```

Distance operators: `<->` L2, `<=>` cosine distance, `<#>` negative inner product.

## 5. Hybrid Search with Full-Text Search

Add a generated `tsvector` column and a GIN index:

```sql
ALTER TABLE langchain_pg_embedding
    ADD COLUMN IF NOT EXISTS tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', coalesce(document, ''))) STORED;

CREATE INDEX IF NOT EXISTS langchain_pg_embedding_tsv ON langchain_pg_embedding USING gin (tsv);
```

Fuse dense and lexical rankings with Reciprocal Rank Fusion:

```sql
-- Hybrid search in Postgres: dense (pgvector cosine distance) + lexical (full-text rank), fused with RRF.
WITH dense AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> '[...query embedding...]') AS rank
    FROM langchain_pg_embedding
    ORDER BY embedding <=> '[...query embedding...]'
    LIMIT 20
),
lexical AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank(tsv, websearch_to_tsquery('english', 'postgres vector')) DESC) AS rank
    FROM langchain_pg_embedding
    WHERE tsv @@ websearch_to_tsquery('english', 'postgres vector')
    LIMIT 20
)
SELECT e.id, e.document,
       coalesce(1.0 / (60 + d.rank), 0) + coalesce(1.0 / (60 + l.rank), 0) AS rrf_score
FROM langchain_pg_embedding e
LEFT JOIN dense d ON d.id = e.id
LEFT JOIN lexical l ON l.id = e.id
WHERE d.id IS NOT NULL OR l.id IS NOT NULL
ORDER BY rrf_score DESC
LIMIT 5;
```

`langchain-postgres` also offers a newer `PGVectorStore` (`langchain_postgres.v2`) with index helpers and hybrid search configuration; check its docs for the current API.

```mermaid
flowchart LR
    Q[Query] --> E[Embed query]
    Q --> K[websearch_to_tsquery]
    E --> D[Dense top 20<br/>embedding <=> qvec]
    K --> L[Lexical top 20<br/>tsvector @@ tsquery]
    D --> F[Reciprocal Rank Fusion]
    L --> F
    F --> O[Top k chunks + metadata]
```

## 6. Production Tips

- Keep the embedding model identical for indexing and querying.
- Filter by tenant/user metadata **and** enforce access control in SQL.
- Use connection pooling; store credentials in environment variables.
- Monitor query latency and recall on a golden set when changing index parameters.

## Practice
1. Start pgvector, index 20 documents, and compare exact vs HNSW results.
2. Add metadata and test filtered search.
3. Run the hybrid query and compare with dense-only results.

**Back to:** [03-RAG-Systems](README.md) · [RAG Learning Path](RAG-LEARNING-PATH.md) · [Main README](../README.md)

