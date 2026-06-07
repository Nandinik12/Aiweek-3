"""
Tests for the keyword classifier in router.py.

These run without any API calls — they only exercise classify_task() and
the MODEL_MAP wiring.

Run:
    pytest production-llm-client/tests/test_router.py -v
"""

import pytest

from router import TaskType, MODEL_MAP, classify_task


# ---------------------------------------------------------------------------
# Classification basics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("prompt", [
    "Translate 'hello' to Spanish.",
    "What is the capital of Japan?",
    "Convert 100 USD to EUR.",
    "List 5 primary colors.",
    "Spell 'restaurant' backwards.",
])
def test_simple_prompts_route_to_SIMPLE(prompt):
    assert classify_task(prompt) == TaskType.SIMPLE


@pytest.mark.parametrize("prompt", [
    "Explain why the sky is blue.",
    "Analyze the trade-offs between SQL and NoSQL databases.",
    "Compare React and Vue.",
    "Debug this code: def add(a, b): retunr a + b",
    "Design a schema for a library checkout system.",
    "Implement a Python function to reverse a string.",
])
def test_reasoning_prompts_route_to_REASONING(prompt):
    assert classify_task(prompt) == TaskType.REASONING


@pytest.mark.parametrize("prompt", [
    "Write a haiku about Mondays.",
    "Brainstorm 5 names for a SaaS startup.",
    "Compose a limerick.",
    "Imagine a world where time moves backwards.",
])
def test_creative_prompts_route_to_CREATIVE(prompt):
    assert classify_task(prompt) == TaskType.CREATIVE


# ---------------------------------------------------------------------------
# Edge cases — keyword precedence and case insensitivity
# ---------------------------------------------------------------------------

def test_reasoning_takes_precedence_over_creative():
    """A prompt with both reasoning AND creative keywords should be REASONING."""
    prompt = "Explain how to write a good short story."
    assert classify_task(prompt) == TaskType.REASONING


def test_classification_is_case_insensitive():
    assert classify_task("EXPLAIN photosynthesis") == TaskType.REASONING
    assert classify_task("WRITE a poem about owls") == TaskType.CREATIVE


def test_empty_prompt_falls_back_to_SIMPLE():
    assert classify_task("") == TaskType.SIMPLE


def test_prompt_with_no_keywords_falls_back_to_SIMPLE():
    assert classify_task("What time is it?") == TaskType.SIMPLE


# ---------------------------------------------------------------------------
# MODEL_MAP coverage — every TaskType must have a mapped model
# ---------------------------------------------------------------------------

def test_model_map_covers_all_task_types():
    for task_type in TaskType:
        assert task_type in MODEL_MAP, f"{task_type} missing from MODEL_MAP"
        assert isinstance(MODEL_MAP[task_type], str)
        assert MODEL_MAP[task_type] != ""


def test_model_map_routes_simple_to_cheapest_tier():
    """SIMPLE should route to the cheapest of the three — sanity check."""
    # gpt-4o-mini is the cheapest of {gpt-4o-mini, claude-3-5-sonnet, gpt-4o}
    assert "mini" in MODEL_MAP[TaskType.SIMPLE].lower()
