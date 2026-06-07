# Aiweek-3 — Production LLM Stack + Retrieval Pipeline

Two sibling projects exercising the building blocks of a real LLM application:

1. **`production-llm-client/`** — an integrated client class with routing, budget
   guards, retry, caching, and streaming. The class you'd copy into any new
   project to avoid reinventing all five concerns.
2. **`retrieval-pipeline/`** — a full RAG stack: chunking → indexing →
   hybrid retrieval (vector + BM25) → cross-encoder reranking → grounded
   answer generation.

97 tests covering every module, none of which make real API calls.

## Repository layout

```
Aiweek-3/
├── README.md                      ← you are here
├── pytest.ini                     ← markers + asyncio mode + importlib mode
├── .gitignore                     ← keeps .env out of git
├── .env                           ← your API keys (gitignored)
│
├── production-llm-client/
│   ├── src/
│   │   ├── client.py              ← async sequential-vs-concurrent benchmark
│   │   ├── retry.py               ← tenacity wrapper, exponential backoff
│   │   ├── budget.py              ← BudgetTracker (estimate + check + record)
│   │   ├── router.py              ← TaskType + ModelRouter + 50 sample prompts
│   │   └── llm_client.py          ← ProductionLLMClient (the integrated class)
│   └── tests/                     ← 61 tests
│       ├── conftest.py
│       ├── test_retry.py          ← 4 tests
│       ├── test_budget.py         ← 11 tests
│       ├── test_router.py         ← 21 tests
│       └── test_llm_client.py     ← 25 tests (5 required + 20 extra)
│
└── retrieval-pipeline/
    ├── src/
    │   ├── chunkers.py            ← 4 strategies: fixed, recursive, semantic, late
    │   ├── indexer.py             ← Pinecone + OpenAI embeddings
    │   ├── retriever.py           ← HybridRetriever (vector + BM25 + RRF)
    │   └── reranker.py            ← CohereReranker + RAGPipeline + rag_answer
    └── tests/                     ← 36 tests (+ 5 slow tests)
        ├── conftest.py
        ├── test_chunkers.py       ← 7 fast + 5 slow
        ├── test_indexer.py        ← 10 tests
        ├── test_retriever.py      ← 10 tests
        └── test_reranker.py       ← 9 tests
```

## Setup

### 1. Clone + virtualenv

```bash
git clone https://github.com/Nandinik12/Aiweek-3.git
cd Aiweek-3
python -m venv .venv && source .venv/bin/activate
```

### 2. Install dependencies

```bash
# Core (used everywhere)
pip install openai litellm tenacity tiktoken python-dotenv pytest pytest-asyncio httpx

# Retrieval pipeline
pip install pinecone-client cohere rank-bm25 numpy wikipedia
pip install langchain-text-splitters sentence-transformers

# Optional
pip install redis        # only if you want RedisCache
pip install torch transformers  # only for late_chunks_with_embeddings
```

### 3. Get API keys

| Service | Purpose | Where to get a key |
| --- | --- | --- |
| **OpenAI** | LLM completions + embeddings | https://platform.openai.com |
| **Anthropic** | reasoning tier in router (optional) | https://console.anthropic.com |
| **Pinecone** | vector index for retrieval | https://pinecone.io (free tier: 1 index, 100K vectors) |
| **Cohere** | rerank cross-encoder | https://cohere.com (free trial: ~1000 calls/month) |

### 4. Configure `.env`

Create `.env` in the repo root:

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...     # optional
PINECONE_API_KEY=pcsk_...
COHERE_API_KEY=...
```

**`.env` is gitignored.** If you ever accidentally commit one, rotate every key immediately — once a key lands in git history it's permanently compromised.

## Project 1 — `production-llm-client/`

The integrated client wires together five concerns. Use it like this:

```python
from llm_client import ProductionLLMClient, InMemoryCache

client = ProductionLLMClient(
    daily_budget=10.0,
    session_budget=2.0,
    cache=InMemoryCache(),
)

answer = await client.complete("What is the capital of Japan?")

async for token in await client.complete("Tell me a story", stream=True):
    print(token, end="", flush=True)

print(client.report())   # daily_spend, session_spend, remaining
```

### How a call flows

```
   prompt
     │
     ▼
   ModelRouter.route(prompt)   → SIMPLE/REASONING/CREATIVE → model name
     │
     ▼
   Cache.get(key)              → if hit, return immediately (no spend)
     │ (miss)
     ▼
   BudgetTracker.estimate_cost
   BudgetTracker.check_budget  → raises BudgetExceededError if over limit
     │
     ▼
   tenacity_retry(_acompletion) → exponential backoff on 429 / connection
     │
     ▼
   BudgetTracker.compute_actual_cost(response)
   BudgetTracker.record_spend(actual)
     │
     ▼
   Cache.setex(key, ttl, content)
     │
     ▼
   return content
```

### Run the demos

```bash
python production-llm-client/src/client.py   # async benchmark (8–15× speedup)
python production-llm-client/src/router.py   # routing saves ~60% vs always-gpt-4o
```

### Tests

```bash
pytest production-llm-client/tests/ -v
# 61 passed in ~30s
```

| Module | Tests | Coverage |
| --- | --- | --- |
| `test_retry.py` | 4 | recovery, give-up after N, non-retryable pass-through, exponential timing |
| `test_budget.py` | 11 | estimate, actual-cost from response, gating both limits, report shape |
| `test_router.py` | 21 | every task type, keyword precedence, case insensitivity, model map |
| `test_llm_client.py` | 25 | routing (5), caching (6), budget (5), retry (4), streaming (3), edges (2) |

## Project 2 — `retrieval-pipeline/`

Build a question-answering system over a Wikipedia corpus. Each module is
runnable on its own and the four together form an end-to-end RAG chain.

### How it flows

```
   query
     │
     ▼
   HybridRetriever.search(query, top_k=20)
     │         │                          │
     │   vector_search                bm25_search
     │   (Pinecone, cosine)           (in-memory BM25Okapi)
     │         │                          │
     │         └─── reciprocal_rank_fusion ────┐
     │                                          │
     ▼                                          │
   20 candidates ──────────────────────────────┘
     │
     ▼
   CohereReranker.rerank(query, candidates, top_n=5)
     │
     ▼
   5 highly-relevant chunks
     │
     ▼
   RAGPipeline builds grounded prompt:
       "Answer based ONLY on the context below. If the answer
        is not in the context, say 'I don't know.'"
     │
     ▼
   llm.complete(prompt)
     │
     ▼
   { answer, sources, context }
```

### Build the index (one-time)

```bash
python retrieval-pipeline/src/indexer.py
# [ok] Python (programming language): 180 chunks
# [ok] Machine learning: 150 chunks
# ...
# Done. Inserted ~1500 vectors.
```

### Compare chunking strategies

```bash
python retrieval-pipeline/src/chunkers.py
# Source text: 5000 chars
# strategy   | count | avg chars |   min |   max
# fixed      |    11 |       482 |   229 |   512
# recursive  |    12 |       452 |   148 |   495
# semantic   |     5 |       996 |   234 |  1840
# late       |    10 |       498 |   312 |   512
```

### Compare retrieval methods (vector vs BM25 vs hybrid)

```bash
python retrieval-pipeline/src/retriever.py
# Q: BERT architecture
# Vector only:   ...
# BM25 only:     ...
# Hybrid (RRF):  ...
```

### Run the full RAG chain

```bash
python retrieval-pipeline/src/reranker.py
# Q: Who founded OpenAI?
# A: OpenAI was founded by Sam Altman, Elon Musk, Greg Brockman, ...
# Sources (top 3):
#   - OpenAI  (score 0.972)
#   ...
```

### Tests

```bash
# Fast — no model downloads (~1s)
pytest retrieval-pipeline/tests/ -v -m "not slow"
# 36 passed, 5 deselected

# All — includes 5 tests that need MiniLM (~90MB download)
pytest retrieval-pipeline/tests/ -v
```

| Module | Tests | Coverage |
| --- | --- | --- |
| `test_chunkers.py` | 7 + 5 slow | fixed/recursive size + boundaries, semantic topic shifts, late chunks token alignment |
| `test_indexer.py` | 10 | embedding model, batching, metadata, query filter, top_k pass-through |
| `test_retriever.py` | 10 | vector embedding, BM25 exact match, RRF math, full search top_k |
| `test_reranker.py` | 9 | Cohere model + order, top_n clamping, prompt anchors, empty retrieval, source attribution |

## Running the whole test suite

Because both sub-projects have a `tests/conftest.py`, running pytest at the
repo root currently hits a plugin-name collision. Two fixes:

```bash
# Recommended: delete the empty __init__.py files (pytest auto-discovers conftest)
rm production-llm-client/tests/__init__.py retrieval-pipeline/tests/__init__.py
pytest -m "not slow"
# 97 passed

# Or: run each sub-project separately
pytest production-llm-client/tests/
pytest retrieval-pipeline/tests/ -m "not slow"
```

## Push workflow

The remote is already configured. Standard cycle:

```bash
git status                                # confirm .env is NOT in the list
git add .
git commit -m "Your message"
git push                                  # first push uses -u origin main
```

### Security hygiene

If `git status` ever shows `.env` or a key as staged or tracked:

```bash
git rm --cached .env
echo ".env" >> .gitignore
git commit -m "Remove .env from tracking"
# THEN rotate every key that was in that file
```

Both Cohere and Pinecone have one-click rotate; OpenAI has revoke + recreate
under https://platform.openai.com/settings/organization/api-keys.

## Architecture summary

The two projects compose: `RAGPipeline` accepts any object with an async
`complete(prompt)` method as its `llm`, so the natural production wiring is

```python
from llm_client import ProductionLLMClient
from retriever import HybridRetriever
from reranker import CohereReranker, RAGPipeline

llm = ProductionLLMClient(cache=RedisCache("..."))   # routing + budget + retry + cache
retriever = HybridRetriever(pinecone_index, openai_client, all_docs)
reranker = CohereReranker(api_key=os.environ["COHERE_API_KEY"])

pipeline = RAGPipeline(retriever, reranker, llm)
result = await pipeline.answer("What is BERT?")
```

That's a production-grade RAG service in ~10 lines of glue, with every cost
gate, retry, cache lookup, and source attribution handled automatically.

## Production gotchas to remember

- **`BudgetTracker.check_budget` + `record_spend` is not atomic.** Two coroutines can both pass the check before either records. Wrap in `asyncio.Lock` for production.
- **`InMemoryCache` ignores TTL.** Entries live until process death. Use `RedisCache` (or swap in `cachetools.TTLCache`) for production.
- **The pre-flight budget check uses INPUT cost only.** Output cost is unbounded. Cap with `max_tokens` in API calls, or build the estimate as `input_cost + max_tokens * output_rate`.
- **Streaming bypasses the cache.** Caching streams requires buffering the full response, which negates the streaming UX. If you need both, build a wrapper that does streaming-on-miss + buffered-replay-on-hit.
- **Pinecone upsert is upsert.** Re-running `indexer.py` re-embeds AND overwrites every vector. For incremental indexing, track already-indexed IDs externally.
- **Cohere rerank has a 1000-document max per call.** Beyond that you'd need to batch + re-rerank the merged top-N. Not a problem at the 20-candidate scale used here.
- **The RAG prompt's "say 'I don't know'" line is load-bearing.** Without it, gpt-4o-mini will fabricate answers from parametric memory when retrieval fails.

## License

Personal learning project. No license declared — treat as private code.
