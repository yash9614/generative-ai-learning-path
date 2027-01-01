"""Pytest example for Starter 11, using the offline judge.

Run from the repo root:
    uv run --with "deepeval==4.3.7" --with pytest pytest starter-templates/test_deepeval_offline.py
"""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("deepeval")

STARTER = Path(__file__).with_name("11_deepeval_rag_and_agent_eval.py")
spec = importlib.util.spec_from_file_location("deepeval_starter", STARTER)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

METRICS = [
    "faithfulness",
    "answer_relevancy",
    "contextual_precision",
    "contextual_recall",
    "contextual_relevancy",
]


def test_rag_metrics_are_scored_offline():
    rows = mod.evaluate_rag(mod.make_offline_judge())
    assert len(rows) == len(mod.RAG_CASES)
    for row in rows:
        for name in METRICS:
            assert name in row
            assert 0.0 <= row[name] <= 1.0


def test_unsupported_answer_is_less_faithful():
    rows = mod.evaluate_rag(mod.make_offline_judge())
    assert rows[0]["faithfulness"] > rows[2]["faithfulness"]
    assert rows[1]["faithfulness"] > rows[2]["faithfulness"]


def test_tool_correctness():
    rows = mod.evaluate_agent()
    assert rows[0]["tool_correctness"] == 1.0
    assert rows[1]["tool_correctness"] == 0.0
    assert rows[2]["tool_correctness"] == 1.0
