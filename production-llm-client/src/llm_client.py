"""
ProductionLLMClient — one class that wires together everything in this repo.

Features:
    routing  -- pick gpt-4o-mini / sonnet / gpt-4o per prompt (router.py)
    budget   -- pre-flight check + actual-cost accounting (budget.py)
    retry    -- exponential backoff on transient failures (retry.py)
    caching  -- pluggable; ships with an in-memory cache, optional Redis
    streaming-- token-by-token output via async iterator

Design notes:
    - `acompletion_fn` is injectable so tests can substitute a fake LLM
      without monkey-patching litellm globally.
    - `cache` is a Protocol (anything with async `get(key)` and
      `setex(key, ttl, value)`). InMemoryCache is bundled; Redis is
      an optional dependency loaded lazily by RedisCache.
    - Cache key includes the model so force-routing a prompt to a different
      tier doesn't return stale results from a different model.

Setup:
    pip install litellm tenacity tiktoken python-dotenv
    pip install redis    # only if you want Redis caching

Typical usage:
    client = ProductionLLMClient(daily_budget=10.0, cache=InMemoryCache())
    answer = await client.complete("What is the capital of Japan?")
"""

from __future__ import annotations

import hashlib
import logging
from typing import AsyncIterator, Optional, Protocol, Union

import litellm
from tenacity import retry as tenacity_retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from budget import BudgetTracker
from router import ModelRouter

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cache abstraction — implement these two methods to plug in your backend
# ---------------------------------------------------------------------------

class Cache(Protocol):
    async def get(self, key: str) -> Optional[str]: ...
    async def setex(self, key: str, ttl: int, value: str) -> None: ...


class InMemoryCache:
    """Process-local dict-backed cache. TTL is ignored (no eviction)."""

    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    async def get(self, key: str) -> Optional[str]:
        return self._data.get(key)

    async def setex(self, key: str, ttl: int, value: str) -> None:
        self._data[key] = value  # TTL deliberately ignored for simplicity


class RedisCache:
    """Thin wrapper over redis.asyncio with the same async interface."""

    def __init__(self, url: str) -> None:
        # Lazy import so users without redis installed aren't forced to install it.
        import redis.asyncio as redis  # type: ignore
        self._r = redis.from_url(url)

    async def get(self, key: str) -> Optional[str]:
        v = await self._r.get(key)
        return v.decode() if v else None

    async def setex(self, key: str, ttl: int, value: str) -> None:
        await self._r.setex(key, ttl, value)


# ---------------------------------------------------------------------------
# The integrated client
# ---------------------------------------------------------------------------

# Errors worth retrying. Imported lazily — if openai not installed at import,
# the retry decorator falls back to no-op behavior.
try:
    import openai
    RETRYABLE = (openai.RateLimitError, openai.APIConnectionError)
except ImportError:  # pragma: no cover
    RETRYABLE = ()


class ProductionLLMClient:
    """One-stop LLM client: routing + budget + retry + cache + streaming."""

    def __init__(
        self,
        daily_budget: float = 10.0,
        session_budget: float = 2.0,
        cache: Optional[Cache] = None,
        cache_ttl_seconds: int = 3600,
        acompletion_fn=None,
    ) -> None:
        self.budget = BudgetTracker(
            daily_limit_usd=daily_budget,
            session_limit_usd=session_budget,
        )
        self.router = ModelRouter()
        self.cache = cache
        self.cache_ttl = cache_ttl_seconds
        # Injectable so tests don't hit the network.
        self._acompletion = acompletion_fn or litellm.acompletion

    # ---- public API --------------------------------------------------------

    async def complete(
        self,
        prompt: str,
        stream: bool = False,
        force_model: Optional[str] = None,
    ) -> Union[str, AsyncIterator[str]]:
        """Run the prompt. Returns a string, or an async iterator if stream=True.

        For streaming, the caller does:
            async for token in client.complete(prompt, stream=True):
                ...
        """
        model = force_model or self.router.route(prompt)

        # 1. Cache lookup (skipped for streaming — streaming doesn't have
        #    a single response to return; caching streams is doable but
        #    requires either replaying chunks or returning the full string,
        #    and that's a footgun if callers expect chunks.)
        cache_key = self._cache_key(model, prompt)
        if self.cache and not stream:
            cached = await self.cache.get(cache_key)
            if cached is not None:
                logger.info("cache hit for %s", cache_key[:8])
                return cached

        # 2. Pre-flight budget check using estimated INPUT cost
        estimated = self.budget.estimate_cost(prompt, model)
        self.budget.check_budget(estimated)  # raises BudgetExceededError

        # 3. Dispatch — stream or single-shot
        if stream:
            return self._stream(prompt, model)
        return await self._complete_sync(prompt, model, cache_key)

    def report(self) -> dict:
        """Snapshot of current budget usage."""
        return self.budget.report()

    # ---- internals ---------------------------------------------------------

    @staticmethod
    def _cache_key(model: str, prompt: str) -> str:
        """Cache key includes the model — same prompt to different models cache separately."""
        return hashlib.md5(f"{model}::{prompt}".encode()).hexdigest()

    async def _complete_sync(self, prompt: str, model: str, cache_key: str) -> str:
        @tenacity_retry(
            stop=stop_after_attempt(5),
            wait=wait_exponential(multiplier=1, min=1, max=60),
            retry=retry_if_exception_type(RETRYABLE) if RETRYABLE else retry_if_exception_type(()),
            reraise=True,
        )
        async def call_with_retry():
            return await self._acompletion(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )

        response = await call_with_retry()

        # 4. Record ACTUAL cost from response.usage, then cache the answer
        actual = self.budget.compute_actual_cost(response, model)
        self.budget.record_spend(actual)

        content = response.choices[0].message.content
        if self.cache:
            await self.cache.setex(cache_key, self.cache_ttl, content)
        return content

    async def _stream(self, prompt: str, model: str) -> AsyncIterator[str]:
        """Yield string chunks as the model produces them."""
        stream_obj = await self._acompletion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        async for chunk in stream_obj:
            delta = chunk.choices[0].delta
            content = getattr(delta, "content", None)
            if content:
                yield content
