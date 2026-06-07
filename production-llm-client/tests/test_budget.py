"""
Tests for BudgetTracker — no real API calls, all stubs.

Run:
    pytest production-llm-client/tests/test_budget.py -v
"""

from types import SimpleNamespace

import pytest

from budget import BudgetTracker, BudgetExceededError, MODEL_COSTS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fake_response(prompt_tokens: int, completion_tokens: int):
    """Build a stub that mimics openai's response.usage shape."""
    return SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
    )


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------

def test_estimate_cost_is_positive_for_real_prompt():
    tracker = BudgetTracker()
    cost = tracker.estimate_cost("Hello, world!", "gpt-4o-mini")
    assert cost > 0
    # gpt-4o-mini at $0.15/1M, "Hello, world!" is ~4 tokens -> ~$0.0000006
    assert cost < 0.001, f"unexpectedly large estimate: ${cost}"


def test_estimate_cost_scales_with_prompt_length():
    tracker = BudgetTracker()
    short = tracker.estimate_cost("hi", "gpt-4o")
    long = tracker.estimate_cost("hi " * 1000, "gpt-4o")
    assert long > short * 100  # 1000x more tokens should be >> 100x cost


def test_estimate_cost_respects_model_pricing():
    tracker = BudgetTracker()
    prompt = "test prompt"
    expensive = tracker.estimate_cost(prompt, "gpt-4o")          # $5/1M
    cheap = tracker.estimate_cost(prompt, "gpt-4o-mini")         # $0.15/1M
    # gpt-4o is 5.00 / 0.15 = ~33x more expensive per token
    assert expensive / cheap == pytest.approx(5.00 / 0.15, rel=0.01)


# ---------------------------------------------------------------------------
# Actual-cost computation from response
# ---------------------------------------------------------------------------

def test_compute_actual_cost_uses_both_input_and_output():
    tracker = BudgetTracker()
    response = fake_response(prompt_tokens=1000, completion_tokens=500)
    # gpt-4o-mini: input $0.15/1M, output $0.60/1M
    # = 1000 * 0.15/1M + 500 * 0.60/1M
    # = 0.00015 + 0.00030 = 0.00045
    cost = tracker.compute_actual_cost(response, "gpt-4o-mini")
    assert cost == pytest.approx(0.00045, abs=1e-7)


def test_compute_actual_cost_falls_back_for_unknown_model():
    tracker = BudgetTracker()
    response = fake_response(prompt_tokens=1000, completion_tokens=500)
    cost = tracker.compute_actual_cost(response, "made-up-model")
    # Falls back to ($5 input, $15 output)
    expected = 1000 * 5 / 1_000_000 + 500 * 15 / 1_000_000
    assert cost == pytest.approx(expected, abs=1e-7)


# ---------------------------------------------------------------------------
# Gating: check_budget raises before spending
# ---------------------------------------------------------------------------

def test_check_budget_passes_when_under_both_limits():
    tracker = BudgetTracker(daily_limit_usd=10.0, session_limit_usd=2.0)
    # Should not raise
    tracker.check_budget(0.50)


def test_check_budget_raises_when_session_limit_would_be_exceeded():
    tracker = BudgetTracker(daily_limit_usd=10.0, session_limit_usd=1.0)
    tracker.record_spend(0.95)
    with pytest.raises(BudgetExceededError, match="Session limit"):
        tracker.check_budget(0.10)  # 0.95 + 0.10 > 1.0


def test_check_budget_raises_when_daily_limit_would_be_exceeded():
    tracker = BudgetTracker(daily_limit_usd=1.0, session_limit_usd=100.0)
    tracker.record_spend(0.95)
    with pytest.raises(BudgetExceededError, match="Daily limit"):
        tracker.check_budget(0.10)


# ---------------------------------------------------------------------------
# Accounting + reporting
# ---------------------------------------------------------------------------

def test_record_spend_accumulates_into_both_buckets():
    tracker = BudgetTracker()
    tracker.record_spend(0.10)
    tracker.record_spend(0.25)
    report = tracker.report()
    assert report["session_spend"] == pytest.approx(0.35)
    assert report["daily_spend"] == pytest.approx(0.35)


def test_report_shape_includes_limits_and_remaining():
    tracker = BudgetTracker(daily_limit_usd=10.0, session_limit_usd=2.0)
    tracker.record_spend(0.50)
    report = tracker.report()
    assert set(report.keys()) == {
        "daily_spend", "session_spend",
        "daily_limit", "session_limit",
        "daily_remaining", "session_remaining",
    }
    assert report["daily_remaining"] == pytest.approx(9.50)
    assert report["session_remaining"] == pytest.approx(1.50)


# ---------------------------------------------------------------------------
# End-to-end: estimate -> check -> record using a fake response
# ---------------------------------------------------------------------------

def test_end_to_end_flow_with_fake_response():
    tracker = BudgetTracker(daily_limit_usd=10.0, session_limit_usd=2.0)
    prompt = "Summarize this short sentence."
    model = "gpt-4o-mini"

    estimated = tracker.estimate_cost(prompt, model)
    tracker.check_budget(estimated)  # well under limits, won't raise

    response = fake_response(prompt_tokens=6, completion_tokens=20)
    actual = tracker.compute_actual_cost(response, model)
    tracker.record_spend(actual)

    report = tracker.report()
    assert report["session_spend"] > 0
    assert report["session_remaining"] < tracker.session_limit_usd
