from tool_agent import run


def test_lookup_and_currency_conversion():
    result = run("How much is order A-100 in INR?")
    assert result["status"] == "completed"
    assert [c["tool"] for c in result["tool_calls"]] == ["lookup_order", "convert_currency"]
    assert result["answer"] == "Order A-100 costs 2040.00 INR."


def test_delivery_tool_and_unknown_order():
    delivery = run("When will A-200 be delivered?")
    assert delivery["answer"] == "Order A-200 should arrive on 2026-01-15."
    unknown = run("Look up order A-999.")
    assert unknown["tool_calls"][0]["status"] == "error"
    assert unknown["status"] == "completed"
    assert "Unknown order" in unknown["answer"]


def test_step_and_recursion_limits_stop_gracefully():
    stepped = run("How much is order A-100?", max_model_steps=2, loop=True)
    assert stepped["status"] == "step_limit"
    assert stepped["model_steps"] == 2
    assert "Stopped" in stepped["answer"]
    recursive = run("How much is order A-100?", max_model_steps=50, recursion_limit=4, loop=True)
    assert recursive["status"] == "recursion_limit"
    assert "recursion limit" in recursive["answer"]


def test_runs_do_not_share_history():
    first = run("How much is order A-999?")
    second = run("How much is order A-200 in EUR?")
    assert first["tool_calls"][0]["status"] == "error"
    assert second["answer"] == "Order A-200 costs 55.20 EUR."
    assert len(second["tool_calls"]) == 2
