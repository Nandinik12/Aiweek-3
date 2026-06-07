"""
Resilient LLM calls with exponential-backoff retry via tenacity.

Public API:
    resilient_call(prompt, model)            production-ready wrapped call
    with_retry(max_attempts, min_wait, ...)  decorator factory for tests

Behavior:
    On openai.RateLimitError or openai.APIConnectionError, the call is
    retried with exponential backoff: 1s, 2s, 4s, 8s, 16s (clamped at 60s).
    Up to 5 attempts in total before re-raising. Every retry is logged at
    WARNING level via before_sleep_log so you can see the backoff in real time.

Setup:
    pip install tenacity openai python-dotenv

Run:
    python production-llm-client/src/retry.py    # smoke test against the real API
"""

import logging
from typing import Optional

import openai
from openai import AsyncOpenAI
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)

logger = logging.getLogger(__name__)

# Errors worth retrying. RateLimitError = HTTP 429, APIConnectionError = network
# blip. Everything else (auth, bad request, model-not-found) is fatal and
# should NOT be retried — that would just burn quota repeating a broken call.
RETRYABLE_ERRORS = (openai.RateLimitError, openai.APIConnectionError)


def with_retry(
    max_attempts: int = 5,
    min_wait: float = 1.0,
    max_wait: float = 60.0,
):
    """Return a configured @retry decorator.

    Exposing the parameters lets tests use small waits (e.g. 0.01s) without
    rewriting the production defaults.
    """
    return retry(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=1, min=min_wait, max=max_wait),
        retry=retry_if_exception_type(RETRYABLE_ERRORS),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )


# Lazy module-level client so importing this file doesn't require an API key
# (useful for tests). The client is built on first use.
_client: Optional[AsyncOpenAI] = None


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI()
    return _client


@with_retry()
async def resilient_call(prompt: str, model: str = "gpt-4o-mini") -> str:
    """LLM call with automatic retry on rate limit or connection errors."""
    response = await _get_client().chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        timeout=30.0,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    import asyncio
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    result = asyncio.run(resilient_call("Say hi in 5 words."))
    print(result)
