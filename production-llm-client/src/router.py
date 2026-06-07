"""
Model router — pick the right LLM per prompt to save cost.

The premise: most "LLM workloads" are a mix of cheap-easy calls (classify,
translate, extract) and a smaller number of expensive-hard calls (reasoning,
creative generation). Always-routing-to-gpt-4o burns money on the easy ones.
Routing each prompt to a model sized for its task can cut total spend
dramatically while keeping quality where it matters.

This module:
  - Defines a 3-tier TaskType (SIMPLE / REASONING / CREATIVE).
  - Maps each tier to a model (gpt-4o-mini / claude-3-5-sonnet / gpt-4o).
  - Uses keyword heuristics to classify prompts.
  - Provides routed_call() — single call that dispatches to the chosen model.
  - Provides benchmark() — runs 50 sample prompts both routed AND
    always-gpt-4o, prints per-call costs and total savings.

API keys needed (in .env):
    OPENAI_API_KEY=sk-...                  # required for gpt-4o, gpt-4o-mini
    ANTHROPIC_API_KEY=sk-ant-...           # required for claude-3-5-sonnet
                                           # If absent, swap MODEL_MAP entry
                                           # to "gpt-4o" — see comment below.

Install:
    pip install litellm python-dotenv

Run:
    python production-llm-client/src/router.py
"""

from __future__ import annotations

import asyncio
import os
import re
from enum import Enum
from typing import Optional

from dotenv import load_dotenv
from litellm import acompletion, completion_cost

load_dotenv()


class TaskType(Enum):
    SIMPLE = "simple"        # classify, extract, translate, lookup
    REASONING = "reasoning"  # multi-step thinking, code, analysis
    CREATIVE = "creative"    # writing, brainstorming, storytelling


# If you don't have an ANTHROPIC_API_KEY yet, swap the REASONING entry to
# "gpt-4o" — routing still works, just with less model diversity.
MODEL_MAP = {
    TaskType.SIMPLE:    "gpt-4o-mini",                  # ~$0.15/1M in
    TaskType.REASONING: "claude-3-5-sonnet-20241022",   # ~$3.00/1M in
    TaskType.CREATIVE:  "gpt-4o",                       # ~$5.00/1M in
}

REASONING_KEYWORDS = [
    "why", "explain", "analyze", "compare", "design",
    "implement", "debug", "solve", "prove", "derive",
]
CREATIVE_KEYWORDS = [
    "write", "create", "story", "poem", "brainstorm",
    "imagine", "compose", "draft", "invent",
]

# Use word boundaries so "composer" doesn't match "compose", "designate"
# doesn't match "design", etc. Naive substring matching produces false
# positives that drag down routing efficiency.
_REASONING_RE = re.compile(r"\b(" + "|".join(REASONING_KEYWORDS) + r")\b", re.IGNORECASE)
_CREATIVE_RE = re.compile(r"\b(" + "|".join(CREATIVE_KEYWORDS) + r")\b", re.IGNORECASE)


def classify_task(prompt: str) -> TaskType:
    """Route based on keyword presence.

    Order matters: REASONING is checked before CREATIVE so
    "explain how to write a poem" routes to REASONING.
    """
    if _REASONING_RE.search(prompt):
        return TaskType.REASONING
    if _CREATIVE_RE.search(prompt):
        return TaskType.CREATIVE
    return TaskType.SIMPLE


class ModelRouter:
    """OO wrapper around classify_task — what the integrated client uses.

    Lets callers swap MODEL_MAP without monkey-patching globals.
    """

    def __init__(self, model_map: Optional[dict] = None):
        self.model_map = model_map or MODEL_MAP

    def route(self, prompt: str) -> str:
        """Return the model name to use for this prompt."""
        return self.model_map[classify_task(prompt)]

    def classify(self, prompt: str) -> TaskType:
        return classify_task(prompt)


async def routed_call(prompt: str, force_model: Optional[str] = None) -> dict:
    """Run `prompt` through the chosen (or forced) model. Returns a result dict."""
    task_type = classify_task(prompt)
    model = force_model or MODEL_MAP[task_type]
    response = await acompletion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    # litellm.completion_cost handles per-provider pricing differences.
    try:
        cost = completion_cost(completion_response=response)
    except Exception:
        cost = 0.0  # litellm doesn't know this model's price — skip
    return {
        "task_type": task_type.value,
        "model_used": model,
        "content": response.choices[0].message.content,
        "total_tokens": response.usage.total_tokens,
        "cost_usd": cost,
    }


# ---------------------------------------------------------------------------
# 50 sample prompts spanning the 3 task types
# ---------------------------------------------------------------------------

SAMPLE_PROMPTS: list[str] = [
    # ----- SIMPLE (30) — translation, lookup, extract, classify ------------
    "Translate 'hello' to Spanish.",
    "Translate 'good morning' to Japanese.",
    "What is the capital of Japan?",
    "What is the capital of Brazil?",
    "What is the chemical symbol for gold?",
    "What language is spoken in Iceland?",
    "What year did World War II end?",
    "Who is the current president of France?",
    "List 5 primary colors.",
    "Convert 100 USD to EUR using the rate 1 USD = 0.92 EUR.",
    "Round 3.14159 to 2 decimal places.",
    "What is 2 to the power of 10?",
    "What is the boiling point of water in Celsius?",
    "Spell 'restaurant' backwards.",
    "List 3 mammals.",
    "Name the planets in our solar system.",
    "What is the past tense of 'run'?",
    "Give me the abbreviation for 'United Nations'.",
    "What is the largest ocean?",
    "Name 5 European countries.",
    "What is the smallest prime number?",
    "How many days are in February in a leap year?",
    "What's the SI unit of force?",
    "Translate 'thank you' to German.",
    "Identify the verb in: 'She walks to school.'",
    "Convert 32 Fahrenheit to Celsius.",
    "Give me the ISO code for Japan.",
    "What is HTTP short for?",
    "What is the speed of light in km/s?",
    "Name a famous classical composer.",

    # ----- REASONING (15) — explain, analyze, compare, debug, design --------
    "Explain why the sky is blue.",
    "Analyze the trade-offs between SQL and NoSQL databases.",
    "Compare React and Vue for a small dashboard project.",
    "Debug this code: def add(a, b): retunr a + b",
    "Design a schema for a simple library checkout system.",
    "Why does HTTPS use both symmetric and asymmetric encryption?",
    "Explain the difference between processes and threads.",
    "Analyze the causes of the 2008 financial crisis in 3 paragraphs.",
    "Compare gradient descent and Adam optimizers.",
    "Implement a Python function that returns the nth Fibonacci number.",
    "Why is the Big-O of bubble sort O(n^2)?",
    "Explain how a transformer attention head works.",
    "Compare async and threaded I/O in Python.",
    "Debug why this regex (a+)+ takes exponential time on 'aaaaaaab'.",
    "Design an API endpoint for paginated search results.",

    # ----- CREATIVE (5) — write, story, brainstorm, poem -------------------
    "Write a haiku about Monday mornings.",
    "Brainstorm 5 names for a SaaS billing startup.",
    "Write a 2-sentence horror story about a bookshop.",
    "Compose a limerick about a programmer who can't find a bug.",
    "Imagine a world where gravity reverses every full moon — describe it briefly.",
]


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

async def benchmark(prompts: Optional[list[str]] = None) -> dict:
    """Run prompts both routed AND always-gpt-4o, compare total cost."""
    prompts = prompts or SAMPLE_PROMPTS
    n = len(prompts)

    print(f"Routing {n} prompts...")
    routed = await asyncio.gather(*[routed_call(p) for p in prompts])
    routed_cost = sum(r["cost_usd"] for r in routed)

    print(f"Re-running {n} prompts on always-gpt-4o for comparison...")
    always = await asyncio.gather(*[routed_call(p, force_model="gpt-4o") for p in prompts])
    always_cost = sum(r["cost_usd"] for r in always)

    # Task-type breakdown
    by_type: dict[str, int] = {}
    for r in routed:
        by_type[r["task_type"]] = by_type.get(r["task_type"], 0) + 1

    savings = always_cost - routed_cost
    pct = (savings / always_cost * 100) if always_cost else 0

    print()
    print(f"Routed (mixed models): ${routed_cost:.4f}")
    print(f"Always gpt-4o:         ${always_cost:.4f}")
    print(f"Savings:               ${savings:.4f} ({pct:.0f}% less)")
    print(f"Routing breakdown:     {by_type}")

    return {
        "n_prompts": n,
        "routed_cost": routed_cost,
        "always_gpt4o_cost": always_cost,
        "savings_usd": savings,
        "savings_pct": pct,
        "task_breakdown": by_type,
    }


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY in .env before running.")
    asyncio.run(benchmark())
