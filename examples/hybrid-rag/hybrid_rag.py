"""Minimal hybrid RAG: BM25 + vector search, reciprocal rank fusion, reranking and citations.

One script, no external services. The corpus is built in.

Modes (LLM_PROVIDER):
  offline (default)  hashed bag-of-words vectors and an extractive answer. No keys, no downloads.
  local              sentence-transformers embeddings (BAAI/bge-small-en-v1.5) and a local
                     cross-encoder reranker (cross-encoder/ms-marco-MiniLM-L-6-v2). No chat key.
  groq               local embeddings and reranker, answer from Groq (GROQ_API_KEY).
  openai             local embeddings and reranker, answer from OpenAI (OPENAI_API_KEY).

Model IDs are read from GROQ_MODEL, OPENAI_MODEL and EMBEDDING_MODEL / RERANKER_MODEL.

Usage (from the repo root):
  uv run --extra core --extra rag python examples/hybrid-rag/hybrid_rag.py
  uv run --extra core --extra rag python examples/hybrid-rag/hybrid_rag.py --query "How long do refunds take?"
  LLM_PROVIDER=groq uv run --extra core --extra rag python examples/hybrid-rag/hybrid_rag.py
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
from collections import Counter

from dotenv import load_dotenv

load_dotenv()

# Each chunk keeps a stable id and a source, which become the citation.
CORPUS = [
    {"id": "refunds-1", "source": "refund-policy.md",
     "text": "Customers can request a refund within 30 days of delivery. Refunds are issued to the original payment method within 5 business days after the returned item is received."},
    {"id": "refunds-2", "source": "refund-policy.md",
     "text": "Digital gift cards and downloadable software cannot be refunded once the code has been revealed."},
    {"id": "shipping-1", "source": "shipping.md",
     "text": "Standard shipping takes 3 to 5 business days. Express shipping arrives the next business day for orders placed before 2 pm."},
    {"id": "shipping-2", "source": "shipping.md",
     "text": "International orders may be charged customs duties by the destination country. Delivery usually takes 7 to 14 business days."},
    {"id": "account-1", "source": "account.md",
     "text": "To reset a password, open the sign-in page and choose Forgot password. The reset link expires after 30 minutes."},
    {"id": "account-2", "source": "account.md",
     "text": "Two-factor authentication can be enabled from account security settings using an authenticator app."},
    {"id": "support-1", "source": "support.md",
     "text": "Support replies to email within one business day. Priority support customers receive a reply within 4 hours."},
    {"id": "warranty-1", "source": "warranty.md",
     "text": "Hardware products include a one-year warranty covering manufacturing defects. Accidental damage is not covered."},
]

TOKEN = re.compile(r"[a-z0-9]+")


STOPWORDS = {"a", "an", "the", "to", "of", "for", "in", "on", "is", "are", "do", "does",
             "can", "i", "my", "me", "how", "long", "what", "get", "and", "or"}


def stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25 over the chunk texts."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.avgdl = sum(len(d) for d in docs) / max(len(docs), 1)
        self.df = Counter(term for d in docs for term in set(d))
        self.n = len(docs)

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for doc in self.docs:
            tf = Counter(doc)
            score = 0.0
            for term in query:
                if term not in tf:
                    continue
                idf = math.log(1 + (self.n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                denom = tf[term] + self.k1 * (1 - self.b + self.b * len(doc) / self.avgdl)
                score += idf * tf[term] * (self.k1 + 1) / denom
            out.append(score)
        return out


def hashed_vector(text: str, dim: int = 256) -> list[float]:
    vec = [0.0] * dim
    for tok in tokenize(text):
        h = int.from_bytes(hashlib.sha256(tok.encode()).digest()[:4], "little")
        vec[h % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a, b) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


class Embedder:
    def __init__(self, provider: str):
        self.model = None
        if provider != "offline":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))

    def encode(self, texts: list[str]):
        if self.model is None:
            return [hashed_vector(t) for t in texts]
        return self.model.encode(texts, normalize_embeddings=True)


def rank(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for position, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + position)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


def overlap_rerank(query: str, candidates: list[dict]) -> list[tuple[dict, float]]:
    """Offline reranker: share of query terms found in the chunk, plus a small phrase bonus."""
    q = set(tokenize(query))
    scored = []
    for chunk in candidates:
        terms = set(tokenize(chunk["text"]))
        score = len(q & terms) / max(len(q), 1)
        scored.append((chunk, score))
    return sorted(scored, key=lambda item: -item[1])


def model_rerank(query: str, candidates: list[dict]) -> list[tuple[dict, float]]:
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
    scores = model.predict([(query, c["text"]) for c in candidates])
    pairs = [(c, float(s)) for c, s in zip(candidates, scores)]
    return sorted(pairs, key=lambda item: -item[1])


def extractive_answer(query: str, top: list[dict]) -> str:
    """Offline answer: the sentence in the top chunks with the most query-term overlap."""
    q = set(tokenize(query))
    best, best_score = None, -1.0
    for chunk in top:
        for sentence in re.split(r"(?<=[.!?])\s+", chunk["text"]):
            score = len(q & set(tokenize(sentence)))
            if score > best_score:
                best, best_score = (sentence, chunk), score
    sentence, chunk = best
    return f"{sentence} [{chunk['id']}]"


def llm_answer(provider: str, query: str, top: list[dict]) -> str:
    from langchain.chat_models import init_chat_model
    context = "\n".join(f"[{c['id']}] ({c['source']}) {c['text']}" for c in top)
    prompt = (
        "Answer the question using only the context. Cite chunk ids in square brackets. "
        "If the context does not contain the answer, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}"
    )
    if provider == "groq":
        llm = init_chat_model(os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), model_provider="groq", temperature=0)
    else:
        llm = init_chat_model(os.getenv("OPENAI_MODEL", "gpt-6-luna"), model_provider="openai", reasoning_effort="none")
    return str(llm.invoke(prompt).content)


def retrieve(query: str, provider: str, k_candidates: int = 5, k_final: int = 3):
    bm25 = BM25([tokenize(c["text"]) for c in CORPUS])
    bm25_rank = rank(bm25.scores(tokenize(query)))
    embedder = Embedder(provider)
    doc_vecs = embedder.encode([c["text"] for c in CORPUS])
    q_vec = embedder.encode([query])[0]
    vec_rank = rank([cosine(q_vec, v) for v in doc_vecs])
    fused = rrf([bm25_rank[:k_candidates], vec_rank[:k_candidates]])
    candidates = [CORPUS[i] for i, _ in fused[:k_candidates]]
    reranked = overlap_rerank(query, candidates) if provider == "offline" else model_rerank(query, candidates)
    return bm25_rank, vec_rank, fused, reranked[:k_final]


def show(ids_or_pairs, label):
    if ids_or_pairs and isinstance(ids_or_pairs[0], tuple):
        names = [CORPUS[i]["id"] if isinstance(i, int) else i["id"] for i, _ in ids_or_pairs]
    else:
        names = [CORPUS[i]["id"] for i in ids_or_pairs]
    print(f"{label}: " + ", ".join(names))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--query", default="How long does a refund take to reach my payment method?")
    parser.add_argument("--provider", choices=["offline", "local", "groq", "openai"],
                        default=os.getenv("LLM_PROVIDER", "offline"))
    args = parser.parse_args()
    provider = args.provider

    print(f"Provider: {provider}")
    print(f"Query: {args.query}")
    bm25_rank, vec_rank, fused, top = retrieve(args.query, provider)
    show(bm25_rank[:5], "BM25 top 5")
    show(vec_rank[:5], "Vector top 5")
    show(fused[:5], "Fused (RRF)")
    print("Reranked:")
    for chunk, score in top:
        print(f"  {score:.3f}  [{chunk['id']}] {chunk['source']}")

    chunks = [c for c, _ in top]
    if provider in ("groq", "openai"):
        answer = llm_answer(provider, args.query, chunks)
    else:
        answer = extractive_answer(args.query, chunks)
    print(f"Answer: {answer}")
    print("Citations:")
    for chunk in chunks:
        print(f"  [{chunk['id']}] {chunk['source']}: {chunk['text']}")


if __name__ == "__main__":
    main()
