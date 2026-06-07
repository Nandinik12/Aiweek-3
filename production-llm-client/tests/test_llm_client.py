"""
25 tests for ProductionLLMClient. No real API calls — all LLM calls are
served by an injected fake `acompletion_fn`.

Required-by-spec tests:
    test_budget_exceeded_raises_error
    test_cache_hit_skips_api_call
    test_routing_sends_simple_to_mini
    test_retry_on_rate_limit
    test_streaming_yields_tokens

Run:
    pytest production-llm-client/tests/test_llm_client.py -v
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

import httpx
import openai
import pytest

from budget import BudgetExceededError
from llm_client import InMemoryCache, ProductionLLMClient
from router import TaskType


# ===========================================================================
# Helpers — build fake LLM responses without hitting the network
# ===========================================================================

def fake_response(content: str = "ok", prompt_tokens: int = 10, completion_tokens: int = 20):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def make_recording_completion(content: str = "ok"):
    """Returns (acompletion_fn, call_log). call_log accumulates kwargs of every call."""
    log: list[dict] = []

    async def fake(**kwargs):
        log.append(kwargs)
        if kwargs.get("stream"):
            async def gen():
                for tok in content.split():
                    yield SimpleNamespace(choices=[
                        SimpleNamespace(delta=SimpleNamespace(content=tok + " "))
                    ])
            return gen()
        return fake_response(content)

    return fake, log


def make_flaky_completion(fail_count: int, content: str = "ok"):
    """Fakes `fail_count` RateLimitErrors before returning a real response."""
    state = {"calls": 0}

    def make_err():
        request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        response = httpx.Response(status_code=429, request=request)
        return openai.RateLimitError(message="rate limited", response=response, body={})

    async def fake(**kwargs):
        state["calls"] += 1
        if state["calls"] <= fail_count:
            raise make_err()
        return fake_response(content)

    return fake, state


# ===========================================================================
# 1. ROUTING (5 tests, including required test_routing_sends_simple_to_mini)
# ===========================================================================

@pytest.mark.asyncio
async def test_routing_sends_simple_to_mini():
    fake, log = make_recording_completion()
    client = ProductionLLMClient(acompletion_fn=fake)
    await client.complete("What is the capital of Japan?")
    assert log[0]["model"] == "gpt-4o-mini"


@pytest.mark.asyncio
async def test_routing_sends_reasoning_to_sonnet():
    fake, log = make_recording_completion()
    client = ProductionLLMClient(acompletion_fn=fake)
    await client.complete("Explain how OAuth 2.0 works.")
    assert log[0]["model"] == "claude-3-5-sonnet-20241022"


@pytest.mark.asyncio
async def test_routing_sends_creative_to_gpt4o():
    fake, log = make_recording_completion()
    client = ProductionLLMClient(acompletion_fn=fake)
    await client.complete("Write a haiku about pretzels.")
    assert log[0]["model"] == "gpt-4o"


@pytest.mark.asyncio
async def test_force_model_overrides_router():
    fake, log = make_recording_completion()
    client = ProductionLLMClient(acompletion_fn=fake)
    await client.complete("Capital of France?", force_model="gpt-4o")
    assert log[0]["model"] == "gpt-4o"


@pytest.mark.asyncio
async def test_router_classify_returns_enum():
    client = ProductionLLMClient()
    assert client.router.classify("Translate to French") == TaskType.SIMPLE
    assert client.router.classify("Explain photosynthesis") == TaskType.REASONING
    assert client.router.classify("Write a story") == TaskType.CREATIVE


# ===========================================================================
# 2. CACHING (6 tests, including required test_cache_hit_skips_api_call)
# ===========================================================================

@pytest.mark.asyncio
async def test_cache_hit_skips_api_call():
    fake, log = make_recording_completion("first")
    cache = InMemoryCache()
    client = ProductionLLMClient(acompletion_fn=fake, cache=cache)
    # First call hits the LLM
    r1 = await client.complete("ping")
    assert r1 == "first"
    assert len(log) == 1
    # Second call should be served from cache — log stays at 1
    r2 = await client.complete("ping")
    assert r2 == "first"
    assert len(log) == 1, "second call should NOT have hit the LLM"


@pytest.mark.asyncio
async def test_cache_miss_calls_api():
    fake, log = make_recording_completion()
    cache = InMemoryCache()
    client = ProductionLLMClient(acompletion_fn=fake, cache=cache)
    await client.complete("first prompt")
    await client.complete("second different prompt")
    assert len(log) == 2


@pytest.mark.asyncio
async def test_cache_stores_response_after_call():
    fake, _ = make_recording_completion("stored value")
    cache = InMemoryCache()
    client = ProductionLLMClient(acompletion_fn=fake, cache=cache)
    await client.complete("ping")
    key = client._cache_key(client.router.route("ping"), "ping")
    assert await cache.get(key) == "stored value"


@pytest.mark.asyncio
async def test_cache_key_is_deterministic():
    client = ProductionLLMClient()
    k1 = client._cache_key("gpt-4o", "hello")
    k2 = client._cache_key("gpt-4o", "hello")
    assert k1 == k2


@pytest.mark.asyncio
async def test_cache_key_differs_for_different_models():
    client = ProductionLLMClient()
    a = client._cache_key("gpt-4o", "hello")
    b = client._cache_key("gpt-4o-mini", "hello")
    assert a != b


@pytest.mark.asyncio
async def test_complete_with_no_cache_still_works():
    fake, log = make_recording_completion("noredis")
    client = ProductionLLMClient(acompletion_fn=fake, cache=None)
    r = await client.complete("ping")
    assert r == "noredis"
    # Second call still hits the LLM (no cache to hit)
    await client.complete("ping")
    assert len(log) == 2


# ===========================================================================
# 3. BUDGET (5 tests, including required test_budget_exceeded_raises_error)
# ===========================================================================

@pytest.mark.asyncio
async def test_budget_exceeded_raises_error():
    fake, _ = make_recording_completion()
    # daily/session limits practically zero — first call must exceed
    client = ProductionLLMClient(
        daily_budget=1e-12, session_budget=1e-12, acompletion_fn=fake,
    )
    with pytest.raises(BudgetExceededError):
        await client.complete("any non-empty prompt")


@pytest.mark.asyncio
async def test_no_api_call_when_budget_exceeded():
    fake, log = make_recording_completion()
    client = ProductionLLMClient(
        daily_budget=1e-12, session_budget=1e-12, acompletion_fn=fake,
    )
    with pytest.raises(BudgetExceededError):
        await client.complete("never gets sent")
    assert len(log) == 0, "budget guard should fire BEFORE the LLM call"


@pytest.mark.asyncio
async def test_complete_records_actual_spend():
    fake, _ = make_recording_completion()
    client = ProductionLLMClient(acompletion_fn=fake)
    before = client.report()["session_spend"]
    await client.complete("anything")
    after = client.report()["session_spend"]
    assert after > before


@pytest.mark.asyncio
async def test_multiple_calls_accumulate_spend():
    fake, _ = make_recording_completion()
    client = ProductionLLMClient(acompletion_fn=fake)
    await client.complete("call one")
    spend_1 = client.report()["session_spend"]
    await client.complete("call two")
    spend_2 = client.report()["session_spend"]
    assert spend_2 > spend_1


@pytest.mark.asyncio
async def test_report_shape():
    client = ProductionLLMClient(daily_budget=10.0, session_budget=2.0)
    r = client.report()
    assert {"daily_spend", "session_spend", "daily_remaining", "session_remaining"} <= set(r)
    assert r["daily_remaining"] == 10.0
    assert r["session_remaining"] == 2.0


# ===========================================================================
# 4. RETRY (4 tests, including required test_retry_on_rate_limit)
# ===========================================================================

@pytest.mark.asyncio
async def test_retry_on_rate_limit():
    """Fail twice, succeed third time. Client should return the final response."""
    fake, state = make_flaky_completion(fail_count=2, content="recovered")
    client = ProductionLLMClient(acompletion_fn=fake)
    result = await client.complete("any prompt")
    assert result == "recovered"
    assert state["calls"] == 3


@pytest.mark.asyncio
async def test_retry_exhausts_and_reraises():
    """5 attempts allowed, function fails 10 times → caller sees the openai error."""
    fake, state = make_flaky_completion(fail_count=10)
    client = ProductionLLMClient(acompletion_fn=fake)
    with pytest.raises(openai.RateLimitError):
        await client.complete("any prompt")
    assert state["calls"] == 5  # tenacity stop_after_attempt(5)


@pytest.mark.asyncio
async def test_non_retryable_errors_propagate_immediately():
    """A ValueError isn't in RETRYABLE — should raise on first attempt with no retry."""
    state = {"calls": 0}

    async def boom(**_):
        state["calls"] += 1
        raise ValueError("permanent bug")

    client = ProductionLLMClient(acompletion_fn=boom)
    with pytest.raises(ValueError):
        await client.complete("anything")
    assert state["calls"] == 1


@pytest.mark.asyncio
async def test_retry_records_spend_only_on_success():
    """Spend should reflect the successful call only — failed attempts cost nothing."""
    fake, _ = make_flaky_completion(fail_count=2, content="ok")
    client = ProductionLLMClient(acompletion_fn=fake)
    await client.complete("ping")
    # The fake response has prompt_tokens=10, completion_tokens=20.
    # gpt-4o-mini cost: (10*0.15 + 20*0.60) / 1M = (1.5 + 12) / 1M = 0.0000135
    assert client.report()["session_spend"] == pytest.approx(0.0000135, rel=0.01)


# ===========================================================================
# 5. STREAMING (3 tests, including required test_streaming_yields_tokens)
# ===========================================================================

@pytest.mark.asyncio
async def test_streaming_yields_tokens():
    fake, _ = make_recording_completion("hello world streaming")
    client = ProductionLLMClient(acompletion_fn=fake)
    chunks = []
    async for tok in await client.complete("anything", stream=True):
        chunks.append(tok)
    assert len(chunks) == 3  # "hello", "world", "streaming"


@pytest.mark.asyncio
async def test_streaming_concatenates_to_full_message():
    fake, _ = make_recording_completion("alpha beta gamma")
    client = ProductionLLMClient(acompletion_fn=fake)
    chunks = []
    async for tok in await client.complete("anything", stream=True):
        chunks.append(tok)
    assert "".join(chunks).strip() == "alpha beta gamma"


@pytest.mark.asyncio
async def test_streaming_call_sets_stream_true_on_llm():
    fake, log = make_recording_completion("x y z")
    client = ProductionLLMClient(acompletion_fn=fake)
    async for _ in await client.complete("anything", stream=True):
        pass
    assert log[0].get("stream") is True


# ===========================================================================
# 6. INTEGRATION EDGE CASES (2 tests)
# ===========================================================================

@pytest.mark.asyncio
async def test_in_memory_cache_round_trip():
    cache = InMemoryCache()
    assert await cache.get("missing") is None
    await cache.setex("k", 60, "v")
    assert await cache.get("k") == "v"


@pytest.mark.asyncio
async def test_complete_does_not_record_spend_on_cache_hit():
    """Cache hits should be free — they don't burn budget."""
    fake, _ = make_recording_completion("cached value")
    cache = InMemoryCache()
    client = ProductionLLMClient(acompletion_fn=fake, cache=cache)

    await client.complete("ping")              # first call records spend
    spend_after_first = client.report()["session_spend"]

    await client.complete("ping")              # cache hit — no spend
    spend_after_second = client.report()["session_spend"]

    assert spend_after_second == spend_after_first
