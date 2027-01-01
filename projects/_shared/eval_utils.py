"""Small evaluation helpers shared by the project starters. Standard library only."""
from __future__ import annotations

import json
import re
from pathlib import Path

STOPWORDS = {
    "a", "an", "the", "to", "of", "for", "in", "on", "is", "are", "was", "were", "do",
    "does", "can", "i", "my", "me", "how", "what", "get", "and", "or", "it", "this",
    "that", "with", "from", "by", "as", "be", "at", "your", "you", "after", "before",
}


def load_jsonl(path: str | Path) -> list[dict]:
    items = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
    return items


def hit_at_k(retrieved: list[str], relevant: list[str], k: int = 3) -> float:
    """1.0 if any relevant document appears in the first k results."""
    if k < 1:
        raise ValueError("k must be at least 1")
    return float(bool(set(retrieved[:k]) & set(relevant)))


def reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    rel = set(relevant)
    for position, doc_id in enumerate(retrieved, 1):
        if doc_id in rel:
            return 1.0 / position
    return 0.0


def mrr(results: list[list[str]], relevant: list[list[str]]) -> float:
    """Mean reciprocal rank over a set of queries."""
    if len(results) != len(relevant):
        raise ValueError("results and relevant must have the same length")
    if not results:
        return 0.0
    return sum(reciprocal_rank(r, g) for r, g in zip(results, relevant)) / len(results)


def words(text: str) -> list[str]:
    text = re.sub(r"\[[A-Za-z0-9_-]+\]", " ", text)  # drop citation markers such as [refunds-1]
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def groundedness(answer: str, contexts: list[str]) -> float:
    """Lexical proxy: share of answer words found in the retrieved context.

    This is not an LLM-judged faithfulness score. It does not detect reversed
    meaning, such as a missing 'not', or a fact attached to the wrong entity.
    """
    answer_words = words(answer)
    if not answer_words:
        return 0.0
    context = set(words(" ".join(contexts)))
    return sum(w in context for w in answer_words) / len(answer_words)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
