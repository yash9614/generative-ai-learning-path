"""
Starter 14 - Multimodal RAG over text, tables and images with local Qdrant.

Inspired by the multimodal RAG project and production-design assignment in Sunny
Savita's Full-Stack GenAI Bootcamp (Classes 38-39 and Assignment-05). Independent
implementation.

Design points:
  - one Qdrant collection holds text, table and image records
  - every point carries tenant_id, document_id, page and content_type in its payload
  - retrieval uses QdrantClient.query_points and filters by tenant inside the query
  - optional content_type filter (for example, only tables)
  - re-ingestion replaces a document's points instead of duplicating them
  - image records are searchable through a caption stored at ingestion time

Offline mode uses deterministic hashed embeddings, so no model download or key is
needed. Without --offline, local sentence-transformers embeddings are used.
Generation is left to the caller (for example Groq openai/gpt-oss-20b); this starter
focuses on ingestion and filtered retrieval.

Usage (from the repo root):
    uv run --extra multimodal python starter-templates/14_multimodal_qdrant_rag.py --self-test
    uv run --extra multimodal python starter-templates/14_multimodal_qdrant_rag.py --offline --query "travel claim limit"
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
import uuid

from qdrant_client import QdrantClient, models

COLLECTION = "multimodal_docs"
DIM = 128

# Original sample records: text, Markdown tables, and image captions.
SAMPLE_RECORDS = [
    {"tenant_id": "acme", "document_id": "handbook", "page": 1, "content_type": "text",
     "text": "The employee probation period is six months."},
    {"tenant_id": "acme", "document_id": "handbook", "page": 2, "content_type": "table",
     "text": "| Item | Limit |\n| --- | --- |\n| Travel claim | 30 days |\n| Home office | 500 dollars |"},
    {"tenant_id": "acme", "document_id": "handbook", "page": 3, "content_type": "image",
     "text": "Org chart image: finance team reports to the CFO, engineering team reports to the CTO.",
     "image_path": "images/org_chart.png"},
    {"tenant_id": "globex", "document_id": "secret", "page": 1, "content_type": "text",
     "text": "Globex travel claim limit is 90 days and must stay private."},
]


def hash_embed(text: str, dim: int = DIM) -> list[float]:
    vec = [0.0] * dim
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        h = int.from_bytes(hashlib.sha256(tok.encode()).digest()[:4], "little")
        vec[h % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class Embedder:
    def __init__(self, offline: bool):
        self.offline = offline
        self.model = None
        if not offline:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    @property
    def dim(self) -> int:
        if self.offline:
            return DIM
        return int(self.model.get_embedding_dimension())

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.offline:
            return [hash_embed(t) for t in texts]
        return [v.tolist() for v in self.model.encode(texts, normalize_embeddings=True)]


def point_id(record: dict) -> str:
    key = f"{record['tenant_id']}|{record['document_id']}|{record['page']}|{record['content_type']}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


class MultimodalIndex:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=embedder.dim, distance=models.Distance.COSINE),
        )

    def ingest(self, records: list[dict]) -> int:
        """Upsert records. Re-ingesting the same document replaces its previous points."""
        docs = {(r["tenant_id"], r["document_id"]) for r in records}
        for tenant, doc in docs:
            self.client.delete(
                COLLECTION,
                points_selector=models.FilterSelector(filter=models.Filter(must=[
                    models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant)),
                    models.FieldCondition(key="document_id", match=models.MatchValue(value=doc)),
                ])),
            )
        vectors = self.embedder.embed([r["text"] for r in records])
        points = [models.PointStruct(id=point_id(r), vector=v, payload=dict(r)) for r, v in zip(records, vectors)]
        self.client.upsert(COLLECTION, points=points)
        return len(points)

    def search(self, query: str, tenant_id: str, k: int = 3, content_type: str | None = None) -> list[dict]:
        must = [models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id))]
        if content_type:
            must.append(models.FieldCondition(key="content_type", match=models.MatchValue(value=content_type)))
        result = self.client.query_points(
            COLLECTION,
            query=self.embedder.embed([query])[0],
            query_filter=models.Filter(must=must),
            limit=k,
            with_payload=True,
        )
        return [{**p.payload, "score": p.score} for p in result.points]

    def count(self) -> int:
        return self.client.count(COLLECTION, exact=True).count


def self_test() -> int:
    failures = 0

    def check(name, ok, detail=""):
        nonlocal failures
        failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))

    index = MultimodalIndex(Embedder(offline=True))
    n = index.ingest(SAMPLE_RECORDS)
    check("all sample records are indexed", n == 4 and index.count() == 4)

    hits = index.search("travel claim limit", "acme", k=3)
    check("table record is retrieved for a table question",
          any(h["content_type"] == "table" and "Travel claim" in h["text"] for h in hits),
          ", ".join(f"{h['content_type']}:{h['document_id']}" for h in hits))
    check("tenant filter blocks another tenant's content",
          all(h["tenant_id"] == "acme" for h in hits) and not any("Globex" in h["text"] for h in hits))

    globex = index.search("travel claim limit", "globex", k=3)
    check("the other tenant only sees its own records", globex and all(h["tenant_id"] == "globex" for h in globex))

    images = index.search("who does the finance team report to", "acme", k=2, content_type="image")
    check("image records are searchable by caption and content_type filter",
          images and all(h["content_type"] == "image" for h in images) and "CFO" in images[0]["text"])
    check("results carry citation metadata",
          all({"document_id", "page", "content_type"} <= set(h) for h in hits))

    index.ingest(SAMPLE_RECORDS)
    check("re-ingesting a document does not duplicate points", index.count() == 4, f"count {index.count()}")

    updated = [dict(r) for r in SAMPLE_RECORDS if r["document_id"] == "handbook"]
    updated = [r for r in updated if r["content_type"] != "image"]
    index.ingest(updated)
    check("re-ingestion replaces removed parts of a document", index.count() == 3, f"count {index.count()}")

    print("ALL OFFLINE TESTS PASSED" if not failures else f"{failures} CHECK(S) FAILED")
    return 1 if failures else 0


def main() -> int:
    p = argparse.ArgumentParser(description="Multimodal RAG retrieval with local Qdrant")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--offline", action="store_true", help="hashed embeddings, no download")
    p.add_argument("--query", default="travel claim limit")
    p.add_argument("--tenant", default="acme")
    p.add_argument("--content-type", choices=["text", "table", "image"])
    args = p.parse_args()
    if args.self_test:
        return self_test()
    index = MultimodalIndex(Embedder(offline=args.offline))
    index.ingest(SAMPLE_RECORDS)
    for hit in index.search(args.query, args.tenant, content_type=args.content_type):
        print(f"[{hit['content_type']}] {hit['document_id']} p.{hit['page']} score={hit['score']:.3f}")
        print(hit["text"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
