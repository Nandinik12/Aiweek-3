"""
Async LLM client — sequential vs concurrent benchmark, with budget guard.

Demonstrates the wall-clock difference between awaiting calls one at a time
vs. firing them all concurrently with asyncio.gather. Because each API call
is dominated by network + model latency (not CPU), Python's asyncio gives
near-linear speedup up to your account's rate limit.

Every call goes through BudgetTracker, which:
  - estimates input cost and refuses to dispatch if it would breach a limit
  - records the actual cost (input + output tokens) after the response returns

Setup:
    pip install openai python-dotenv tiktoken
    export OPENAI_API_KEY=sk-...

Run:
    python production-llm-client/src/client.py
"""

import asyncio
import json
import os
import time

from dotenv import load_dotenv
from openai import AsyncOpenAI

from budget import BudgetTracker

load_dotenv()

client = AsyncOpenAI()
MODEL = "gpt-4o-mini"
N_PROMPTS = 20

# One tracker shared by every call in this process. Tune the limits to taste.
tracker = BudgetTracker(daily_limit_usd=10.0, session_limit_usd=2.0)


async def ask_async(prompt: str, model: str = MODEL) -> str:
    """LLM call with budget gating before + actual-cost accounting after."""
    estimated = tracker.estimate_cost(prompt, model)
    tracker.check_budget(estimated)  # raises BudgetExceededError

    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )

    actual = tracker.compute_actual_cost(response, model)
    tracker.record_spend(actual)
    return response.choices[0].message.content


async def benchmark() -> None:
    prompts = [f"What is {i} + {i}? Reply with just the number." for i in range(N_PROMPTS)]

    # Sequential — each call waits for the previous one to finish.
    t0 = time.perf_counter()
    seq_results = []
    for p in prompts:
        seq_results.append(await ask_async(p))
    seq_time = time.perf_counter() - t0

    # Concurrent — all calls in flight simultaneously.
    t0 = time.perf_counter()
    conc_results = await asyncio.gather(*[ask_async(p) for p in prompts])
    conc_time = time.perf_counter() - t0

    print(f"Sequential: {seq_time:.1f}s   ({seq_time / N_PROMPTS * 1000:.0f} ms/call)")
    print(f"Concurrent: {conc_time:.1f}s   ({conc_time / N_PROMPTS * 1000:.0f} ms/call avg)")
    print(f"Speedup:    {seq_time / conc_time:.1f}x")

    # Spot-check the outputs (first three) so you can see the calls actually returned data.
    print("\nFirst three concurrent results:")
    for i, (p, r) in enumerate(zip(prompts[:3], conc_results[:3])):
        print(f"  {p}  ->  {r.strip()}")

    # Budget report — total spend across all 40 calls (20 seq + 20 concurrent)
    print("\nBudget report:")
    print(json.dumps(tracker.report(), indent=2))


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY is not set. Create a .env file or export it before running."
        )
    asyncio.run(benchmark())
