"""
Budget tracking for LLM calls — pre-check + post-call accounting.

Usage:
    tracker = BudgetTracker(daily_limit_usd=10.0, session_limit_usd=2.0)

    # Before the call: estimate input cost and bail if it would bust budget
    estimated = tracker.estimate_cost(prompt, model)
    tracker.check_budget(estimated)        # raises BudgetExceededError

    response = await client.chat.completions.create(...)

    # After the call: record the ACTUAL cost (input + output tokens)
    actual = tracker.compute_actual_cost(response, model)
    tracker.record_spend(actual)

Why two-step (estimate -> check, then actual -> record):
    - Pre-check uses estimated INPUT cost only. Output tokens are unknowable
      until the model responds.
    - Post-call uses the REAL token usage from the response.
    - Recording the actual (not estimated) cost is what keeps the daily ledger
      from drifting over time.

Concurrency caveat:
    check_budget + record_spend is not atomic. Two coroutines could both
    pass the check before either records. For learning/dev usage this is
    fine. For production, wrap both in an asyncio.Lock or use a single
    process-wide enforcement service.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import tiktoken


# Per-1M-token costs (USD). Input cost / output cost.
MODEL_COSTS = {
    "gpt-4o":             {"input": 5.00, "output": 15.00},
    "gpt-4o-mini":        {"input": 0.15, "output": 0.60},
    "claude-3-5-sonnet":  {"input": 3.00, "output": 15.00},
    "claude-3-haiku":     {"input": 0.25, "output": 1.25},
}

# Used to tokenize for the input-cost estimate. o200k_base is the gpt-4o
# tokenizer; close enough for the other models that we don't bother with
# per-model tokenizers. The estimate is a budget guard, not a billing system.
_DEFAULT_TOKENIZER = "gpt-4o"


class BudgetExceededError(Exception):
    """Raised when a call would push spend past a configured limit."""


@dataclass
class BudgetTracker:
    daily_limit_usd: float = 10.0
    session_limit_usd: float = 2.0
    _daily_spend: dict = field(default_factory=dict)
    _session_spend: float = 0.0

    # ----- estimation ------------------------------------------------------

    def estimate_cost(self, prompt: str, model: str) -> float:
        """Estimate INPUT cost before making the call.

        Output cost can't be estimated reliably ahead of time. Some teams add
        a fudge factor (e.g. estimate_input + 2 * estimate_input * output_rate)
        for stricter guarding; this implementation deliberately stays simple.
        """
        enc = tiktoken.encoding_for_model(_DEFAULT_TOKENIZER)
        tokens = len(enc.encode(prompt))
        rate = MODEL_COSTS.get(model, {}).get("input", 5.0)
        return tokens * rate / 1_000_000

    def compute_actual_cost(self, response: Any, model: str) -> float:
        """Compute REAL cost from an OpenAI response object's usage field.

        Works for any object with a `.usage.prompt_tokens` and
        `.usage.completion_tokens` (which is the openai-python response
        shape).
        """
        usage = response.usage
        prompt_tokens = getattr(usage, "prompt_tokens", 0)
        completion_tokens = getattr(usage, "completion_tokens", 0)
        rates = MODEL_COSTS.get(model, {"input": 5.0, "output": 15.0})
        return (
            prompt_tokens * rates["input"] / 1_000_000
            + completion_tokens * rates["output"] / 1_000_000
        )

    # ----- gating ----------------------------------------------------------

    def check_budget(self, estimated_cost: float) -> None:
        """Raise BudgetExceededError if `estimated_cost` would breach a limit."""
        today = date.today().isoformat()
        daily = self._daily_spend.get(today, 0.0)
        if daily + estimated_cost > self.daily_limit_usd:
            raise BudgetExceededError(
                f"Daily limit ${self.daily_limit_usd:.2f} would be exceeded "
                f"(current ${daily:.4f} + estimated ${estimated_cost:.4f})"
            )
        if self._session_spend + estimated_cost > self.session_limit_usd:
            raise BudgetExceededError(
                f"Session limit ${self.session_limit_usd:.2f} would be exceeded "
                f"(current ${self._session_spend:.4f} + estimated ${estimated_cost:.4f})"
            )

    # ----- accounting ------------------------------------------------------

    def record_spend(self, cost: float) -> None:
        today = date.today().isoformat()
        self._daily_spend[today] = self._daily_spend.get(today, 0.0) + cost
        self._session_spend += cost

    def report(self) -> dict:
        today = date.today().isoformat()
        return {
            "daily_spend": self._daily_spend.get(today, 0.0),
            "session_spend": self._session_spend,
            "daily_limit": self.daily_limit_usd,
            "session_limit": self.session_limit_usd,
            "daily_remaining": self.daily_limit_usd - self._daily_spend.get(today, 0.0),
            "session_remaining": self.session_limit_usd - self._session_spend,
        }
