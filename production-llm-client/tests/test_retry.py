"""
Tests for the tenacity-based retry wrapper.

We never hit the real OpenAI API here. Instead we wrap a local async function
with the SAME retry policy and inject failures via a counter. This isolates
the retry logic from network/billing concerns.

Run from the project root:
    pip install pytest pytest-asyncio tenacity openai httpx
    pytest production-llm-client/tests/test_retry.py -v -s
"""

import logging
import time

import httpx
import openai
import pytest

from retry import with_retry


# ---------------------------------------------------------------------------
# Helper — build a real openai.RateLimitError without hitting the API
# ---------------------------------------------------------------------------

def make_rate_limit_error(msg: str = "rate limited") -> openai.RateLimitError:
    """openai.RateLimitError needs a real httpx.Response object to construct."""
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(status_code=429, request=request)
    return openai.RateLimitError(message=msg, response=response, body={})


# ---------------------------------------------------------------------------
# Test 1 — function fails twice, then succeeds: retry should recover
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_retry_recovers_after_transient_failures():
    call_count = {"n": 0}

    @with_retry(max_attempts=5, min_wait=0.01, max_wait=0.05)
    async def flaky():
        call_count["n"] += 1
        if call_count["n"] < 3:
            raise make_rate_limit_error(f"attempt {call_count['n']}")
        return "ok"

    result = await flaky()
    assert result == "ok"
    assert call_count["n"] == 3, f"expected 3 attempts, got {call_count['n']}"


# ---------------------------------------------------------------------------
# Test 2 — stop_after_attempt(2): give up after exactly 2 tries
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_retry_gives_up_after_max_attempts():
    call_count = {"n": 0}

    @with_retry(max_attempts=2, min_wait=0.01, max_wait=0.05)
    async def always_fails():
        call_count["n"] += 1
        raise make_rate_limit_error()

    with pytest.raises(openai.RateLimitError):
        await always_fails()

    assert call_count["n"] == 2, f"expected exactly 2 attempts, got {call_count['n']}"


# ---------------------------------------------------------------------------
# Test 3 — non-retryable errors should propagate immediately (no retry)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_non_retryable_errors_pass_through():
    """Auth/bad-request errors are NOT in RETRYABLE_ERRORS — should raise immediately."""
    call_count = {"n": 0}

    @with_retry(max_attempts=5, min_wait=0.01, max_wait=0.05)
    async def auth_fails():
        call_count["n"] += 1
        raise ValueError("not a retryable error")

    with pytest.raises(ValueError):
        await auth_fails()

    assert call_count["n"] == 1, (
        f"non-retryable error should NOT retry; got {call_count['n']} attempts"
    )


# ---------------------------------------------------------------------------
# Test 4 — exponential backoff timing
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_exponential_backoff_timing(caplog):
    """
    With wait_exponential(multiplier=1, min=1, max=60) and 4 attempts, the
    sleeps between attempts are 1s, 2s, 4s — total minimum wall time ~7s.
    """
    caplog.set_level(logging.WARNING)

    @with_retry(max_attempts=4, min_wait=1, max_wait=60)
    async def always_fails():
        raise make_rate_limit_error()

    t0 = time.perf_counter()
    with pytest.raises(openai.RateLimitError):
        await always_fails()
    elapsed = time.perf_counter() - t0

    # 4 attempts -> 3 sleeps of 1, 2, 4 seconds = 7s lower bound
    assert elapsed >= 6.5, f"expected >= 6.5s of backoff, got {elapsed:.2f}s"
    # Generous upper bound — anything wildly above this would mean the
    # decorator is misconfigured, not random network jitter.
    assert elapsed <= 12.0, f"expected <= 12s, got {elapsed:.2f}s"

    # Sanity: every retry should have produced a WARNING log line
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 3, (
        f"expected 3 backoff WARNINGs (one per sleep), got {len(warnings)}"
    )
