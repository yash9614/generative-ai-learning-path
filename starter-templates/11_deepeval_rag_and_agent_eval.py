"""
Starter 11 - DeepEval for RAG and agent evaluation, with an offline judge.

Inspired by the evaluation sessions in Sunny Savita's Full-Stack GenAI Bootcamp
(Classes 58-59: RAGAS, DeepEval, agent evaluation). Independent implementation.

RAG metrics (LLM-as-a-judge): faithfulness, answer relevancy, contextual precision,
contextual recall, contextual relevancy.
Agent metric (no judge needed): ToolCorrectnessMetric compares the tools an agent
called with the expected tools.

Judges:
  --judge offline  deterministic DeepEvalBaseLLM that needs no key (default for --self-test)
  --judge groq     DeepEval LocalModel pointed at Groq's OpenAI-compatible endpoint,
                   model openai/gpt-oss-20b (needs GROQ_API_KEY)

The offline judge returns schema-valid answers derived from simple word overlap.
It proves the pipeline runs end to end; it is NOT a quality judgement. Use a real
judge model to score a system.

Usage (from the repo root):
    uv run --with "deepeval==4.3.7" python starter-templates/11_deepeval_rag_and_agent_eval.py --self-test
    uv run --with "deepeval==4.3.7" python starter-templates/11_deepeval_rag_and_agent_eval.py --judge groq
"""
from __future__ import annotations

import argparse
import ast
import os
import re
import sys
from typing import Optional

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_DISABLE_PROGRESS_BAR", "YES")

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# A tiny golden set written for this starter.
RAG_CASES = [
    {
        "input": "How long is the probation period?",
        "actual_output": "The probation period is six months.",
        "expected_output": "Six months.",
        "retrieval_context": [
            "The employee probation period is six months.",
            "Travel reimbursement requests must be submitted within 30 days.",
        ],
    },
    {
        "input": "When must travel reimbursement requests be submitted?",
        "actual_output": "Within 30 days.",
        "expected_output": "Within 30 days.",
        "retrieval_context": [
            "Travel reimbursement requests must be submitted within 30 days.",
            "The employee probation period is six months.",
        ],
    },
    {
        "input": "How many paid leaves do employees receive?",
        "actual_output": "Employees can bring pets to the office on Fridays.",
        "expected_output": "20 paid leaves per year after probation.",
        "retrieval_context": [
            "Employees receive 20 paid leaves per year after completing probation.",
        ],
    },
]

AGENT_CASES = [
    {"input": "Look up the leave policy", "called": ["search_policy"], "expected": ["search_policy"]},
    {"input": "Book a meeting room", "called": ["search_policy"], "expected": ["book_room"]},
    {"input": "Check leave balance and book leave", "called": ["check_balance", "book_leave"],
     "expected": ["check_balance", "book_leave"]},
]

STOP = {"the", "a", "an", "is", "are", "of", "to", "in", "on", "do", "does", "how", "what", "when", "must", "be",
        "and", "for", "per", "after", "within", "with"}


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP}


class OfflineJudge:
    """Factory holder so the DeepEval import stays inside functions that need it."""


def make_offline_judge():
    from deepeval.models import DeepEvalBaseLLM

    class _Judge(DeepEvalBaseLLM):
        """Deterministic stand-in judge. Produces schema-valid outputs from word overlap."""

        def __init__(self):
            super().__init__(model="offline-judge")

        def load_model(self):
            return self

        def get_model_name(self) -> str:
            return "offline-judge"

        def generate(self, prompt: str, schema: Optional[type[BaseModel]] = None, **kwargs):
            if schema is None:
                return "offline judge"
            return schema.model_validate(self._payload(prompt, schema)), 0.0

        async def a_generate(self, prompt: str, schema: Optional[type[BaseModel]] = None, **kwargs):
            return self.generate(prompt, schema, **kwargs)

        @staticmethod
        def _payload(prompt: str, schema: type[BaseModel]) -> dict:
            name = schema.__name__
            if name == "Truths":
                return {"truths": _sentences(_last_label(prompt, ["Text:"]))}
            if name == "Claims":
                return {"claims": _sentences(_last_label(prompt, ["AI Output:"]))}
            if name == "Statements":
                return {"statements": _sentences(_last_label(prompt, ["Text:"]))}
            if name in ("Verdicts", "ContextualRelevancyVerdicts"):
                annotation = schema.model_fields["verdicts"].annotation
                context = _context(prompt)
                if "EACH sentence in the given expected output" in prompt:
                    items = _sentences(_last_label(prompt, ["Expected Output:"]))
                    reference = words(" ".join(context))
                elif name == "ContextualRelevancyVerdicts":
                    items = context
                    reference = words(_last_label(prompt, ["Input:"]))
                elif "remotely useful" in prompt:
                    items = context
                    reference = words(_last_label(prompt, ["Expected output:", "Expected Output:"]))
                elif "which claim contradicts" in prompt or "EACH claim contradicts" in prompt:
                    items = _items(_last_label(prompt, ["Claims:"]))
                    reference = words(" ".join(context))
                else:
                    items = _items(_last_label(prompt, ["Statements:"]))
                    reference = words(_last_label(prompt, ["Input:"]))
                return {"verdicts": _verdict_rows(name, items, reference, annotation)}
            if name.endswith("ScoreReason"):
                return {"reason": "Offline judge: verdicts are based on word overlap."}
            raise ValueError(f"Offline judge does not know schema {name}")

    return _Judge()


def _last_label(prompt: str, labels: list[str]) -> str:
    """Text after the last line that starts with one of the labels, up to the final JSON: marker."""
    best = -1
    best_len = 0
    for label in labels:
        for m in re.finditer(r"(?im)^" + re.escape(label), prompt):
            if m.start() > best:
                best, best_len = m.start(), len(m.group(0))
    if best < 0:
        return ""
    rest = prompt[best + best_len:]
    return rest.rsplit("\nJSON:", 1)[0].strip()


def _split_context(text: str) -> list[str]:
    text = text.strip()
    if text.startswith("["):
        try:
            value = ast.literal_eval(text)
            if isinstance(value, list):
                return [str(v) for v in value]
        except (ValueError, SyntaxError):
            pass
    return _sentences(text)


def _sentences(text: str) -> list[str]:
    parts = [p.strip(" -\n\t") for p in re.split(r"(?<=[.!?])\s+|\n", text) if p.strip(" -\n\t")]
    return parts or ([text.strip()] if text.strip() else ["(empty)"])


def _items(text: str) -> list[str]:
    text = text.strip()
    if text.startswith("["):
        try:
            value = ast.literal_eval(text)
            if isinstance(value, list) and value:
                return [str(v) for v in value]
        except (ValueError, SyntaxError):
            pass
    return _sentences(text)


def _context(prompt: str) -> list[str]:
    text = _last_label(prompt, ["Retrieval Contexts:", "Retrieval Context", "Context:"])
    text = re.sub(r"^\s*\(\d+ documents?\):", "", text)
    text = re.split(r"(?im)^(?:Claims|Statements|Expected Output|Input):", text, maxsplit=1)[0]
    return _split_context(text)



def _verdict_rows(schema_name: str, items: list[str], reference: set[str], annotation) -> list[dict]:
    fields = str(annotation)
    rows = []
    for item in items:
        yes = len(words(item) & reference) >= 2
        row = {"verdict": "yes" if yes else "no"}
        if schema_name == "ContextualRelevancyVerdicts":
            row["statement"] = item
            if not yes:
                row["reason"] = "No shared terms with the question (offline judge)."
        elif "ContextualPrecision" in fields or "ContextualRecall" in fields:
            row["reason"] = "Shared terms found (offline judge)." if yes else "No shared terms (offline judge)."
        rows.append(row)
    return rows


def make_groq_judge():
    from deepeval.models import LocalModel

    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit("GROQ_API_KEY is not set. Use --judge offline to run without a key.")
    return LocalModel(model=GROQ_MODEL, api_key=key, base_url=GROQ_BASE_URL, temperature=0)


def evaluate_rag(judge) -> list[dict]:
    from deepeval.metrics import (AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric,
                                  ContextualRelevancyMetric, FaithfulnessMetric)
    from deepeval.test_case import LLMTestCase

    rows = []
    for case in RAG_CASES:
        tc = LLMTestCase(**case)
        metrics = {
            "faithfulness": FaithfulnessMetric(model=judge, async_mode=False, include_reason=False),
            "answer_relevancy": AnswerRelevancyMetric(model=judge, async_mode=False, include_reason=False),
            "contextual_precision": ContextualPrecisionMetric(model=judge, async_mode=False, include_reason=False),
            "contextual_recall": ContextualRecallMetric(model=judge, async_mode=False, include_reason=False),
            "contextual_relevancy": ContextualRelevancyMetric(model=judge, async_mode=False, include_reason=False),
        }
        row = {"input": case["input"]}
        for name, metric in metrics.items():
            row[name] = float(metric.measure(tc, _show_indicator=False))
        rows.append(row)
    return rows


def evaluate_agent() -> list[dict]:
    from deepeval.metrics import ToolCorrectnessMetric
    from deepeval.test_case import LLMTestCase, ToolCall

    rows = []
    for case in AGENT_CASES:
        tc = LLMTestCase(
            input=case["input"],
            actual_output="(tool trace only)",
            tools_called=[ToolCall(name=n) for n in case["called"]],
            expected_tools=[ToolCall(name=n) for n in case["expected"]],
        )
        metric = ToolCorrectnessMetric(model=make_offline_judge())
        metric.measure(tc, _show_indicator=False)
        rows.append({"input": case["input"], "tool_correctness": float(metric.score)})
    return rows


def print_rows(rows: list[dict]) -> None:
    for row in rows:
        scores = ", ".join(f"{k}={v:.2f}" for k, v in row.items() if k != "input")
        print(f"- {row['input']}  {scores}")


def self_test() -> int:
    failures = 0

    def check(name, ok, detail=""):
        nonlocal failures
        failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))

    rag = evaluate_rag(make_offline_judge())
    metric_names = ["faithfulness", "answer_relevancy", "contextual_precision", "contextual_recall", "contextual_relevancy"]
    check("every RAG case gets all five metrics",
          len(rag) == len(RAG_CASES) and all(all(m in r for m in metric_names) for r in rag))
    check("RAG scores are within [0, 1]",
          all(0.0 <= r[m] <= 1.0 for r in rag for m in metric_names))
    print_rows(rag)
    check("supported answers score higher faithfulness than the unsupported answer",
          rag[0]["faithfulness"] > rag[2]["faithfulness"] and rag[1]["faithfulness"] > rag[2]["faithfulness"],
          f"{rag[0]['faithfulness']:.2f}, {rag[1]['faithfulness']:.2f} vs {rag[2]['faithfulness']:.2f}")

    agent = evaluate_agent()
    check("correct tool call scores 1", agent[0]["tool_correctness"] == 1.0)
    check("wrong tool call scores 0", agent[1]["tool_correctness"] == 0.0)
    check("matching multi-tool trace scores 1", agent[2]["tool_correctness"] == 1.0)
    print_rows(agent)
    print("ALL OFFLINE TESTS PASSED" if not failures else f"{failures} CHECK(S) FAILED")
    return 1 if failures else 0


def main() -> int:
    p = argparse.ArgumentParser(description="DeepEval RAG and agent evaluation")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--judge", choices=["offline", "groq"], default="offline")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    judge = make_groq_judge() if args.judge == "groq" else make_offline_judge()
    print(f"RAG metrics (judge: {args.judge})")
    print_rows(evaluate_rag(judge))
    print("Agent tool correctness")
    print_rows(evaluate_agent())
    return 0


if __name__ == "__main__":
    sys.exit(main())
