from pathlib import Path

from eval_utils import groundedness, hit_at_k, load_jsonl, mrr


def test_retrieval_metrics():
    assert hit_at_k(["a", "b", "c"], ["c"], 3) == 1.0
    assert hit_at_k(["a", "b", "c"], ["c"], 2) == 0.0
    assert mrr([["a", "b"], ["c"], ["x"]], [["b"], ["c"], ["z"]]) == 0.5


def test_groundedness_and_template():
    assert groundedness("Refunds take five days. [refunds-1]", ["Refunds take five days."]) == 1.0
    assert groundedness("Completely unrelated", ["Refunds take five days."]) == 0.0
    template = load_jsonl(Path(__file__).with_name("golden_template.jsonl"))
    assert all({"id", "question", "answer", "relevant_doc_ids"} <= set(item) for item in template)
