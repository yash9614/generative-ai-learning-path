"""Evaluate project 3 against the golden set, in process or against a running /ask API."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "_shared"))

from eval_utils import groundedness, hit_at_k, load_jsonl, mean, mrr  # noqa: E402
from rag import MODES, KnowledgeBase, ask  # noqa: E402


def evaluate(golden: list[dict], query_fn) -> dict:
    if not golden:
        raise ValueError("The golden set is empty")
    rankings, hits, grounds, latencies = [], [], [], []
    for item in golden:
        started = time.perf_counter()
        result = query_fn(item["question"])
        latencies.append((time.perf_counter() - started) * 1000)
        ids = [s["id"] for s in result["sources"]]
        rankings.append(ids)
        hits.append(hit_at_k(ids, item["relevant_doc_ids"], 3))
        grounds.append(groundedness(result["answer"], [s["text"] for s in result["sources"]]))
    return {
        "questions": len(golden),
        "hit@3": round(mean(hits), 3),
        "mrr@3": round(mrr(rankings, [g["relevant_doc_ids"] for g in golden]), 3),
        "groundedness": round(mean(grounds), 3),
        "avg_latency_ms": round(mean(latencies), 3),
    }


def http_query(base_url: str, mode: str):
    def call(question: str) -> dict:
        body = json.dumps({"question": question, "mode": mode}).encode("utf-8")
        request = urllib.request.Request(
            base_url.rstrip("/") + "/ask", data=body,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    return call


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=HERE / "golden.jsonl")
    parser.add_argument("--provider", choices=["offline", "groq", "openai"], default=os.getenv("LLM_PROVIDER", "offline"),
                        help="Local provider. With --url, the server's provider is used.")
    parser.add_argument("--url", help="Base URL of a running service, for example http://localhost:8003")
    parser.add_argument("--mode", choices=[*MODES, "all"], default="all")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a table")
    args = parser.parse_args()
    golden = load_jsonl(args.golden)
    modes = list(MODES) if args.mode == "all" else [args.mode]
    results = {}
    kb = None if args.url else KnowledgeBase(qdrant_url=os.getenv("QDRANT_URL") or None)
    try:
        for mode in modes:
            if args.url:
                fn = http_query(args.url, mode)
            else:
                fn = lambda q, mode=mode: ask(kb, q, args.provider, mode)
            results[mode] = evaluate(golden, fn)
    finally:
        if kb is not None:
            kb.close()
    if args.json:
        print(json.dumps(results, indent=2))
        return
    print(f"Golden set: {len(golden)} questions; target: {args.url or 'in-process ' + args.provider}")
    print("| Mode | Hit@3 | MRR@3 | Groundedness | Avg latency (ms) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for mode, r in results.items():
        print(f"| {mode} | {r['hit@3']:.3f} | {r['mrr@3']:.3f} | {r['groundedness']:.3f} | {r['avg_latency_ms']:.3f} |")


if __name__ == "__main__":
    main()
