"""
Cohere reranker + full RAG chain.

Pipeline:
    retriever.search()  -> 20 candidates (vector + BM25, fused)
    reranker.rerank()   -> top 5 by cross-encoder relevance
    llm.complete()      -> answer grounded in the top 5

Why rerank:
    Bi-encoder retrieval (vector + BM25) is fast but coarse. Cross-encoder
    reranking re-scores each (query, doc) pair jointly, catching nuance that
    independent embeddings miss. It's the cheapest, highest-leverage quality
    bump in most RAG pipelines.

Cohere setup:
    1. Sign up at https://cohere.com (free trial: 1000 trial calls/month).
    2. Settings → API keys → create a key.
    3. Add to .env:  COHERE_API_KEY=...

Install:
    pip install cohere
"""

from __future__ import annotations

import os
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Reranker
# ---------------------------------------------------------------------------

class CohereReranker:
    """Wrap Cohere Rerank v3 (English) with a clean Python interface."""

    DEFAULT_MODEL = "rerank-english-v3.0"

    def __init__(self, api_key: Optional[str] = None, cohere_client: Optional[Any] = None):
        if cohere_client is not None:
            self.co = cohere_client
        else:
            import cohere
            self.co = cohere.Client(api_key or os.environ["COHERE_API_KEY"])

    def rerank(self, query: str, documents: list[str], top_n: int = 5) -> list[dict]:
        """Re-score `documents` against `query` and return top_n.

        Each result dict has:
            text          - the original document text
            score         - Cohere relevance score (higher = more relevant)
            original_rank - position in the input `documents` list
        """
        response = self.co.rerank(
            query=query,
            documents=documents,
            model=self.DEFAULT_MODEL,
            top_n=min(top_n, len(documents)),
        )
        return [
            {
                "text": documents[r.index],
                "score": r.relevance_score,
                "original_rank": r.index,
            }
            for r in response.results
        ]


# ---------------------------------------------------------------------------
# Full RAG pipeline
# ---------------------------------------------------------------------------

RAG_PROMPT_TEMPLATE = """Answer based ONLY on the context below. If the answer is \
not in the context, say "I don't know."

Context:
{context}

Question: {question}

Answer:"""


class RAGPipeline:
    """End-to-end RAG: retrieve → rerank → ground the LLM.

    The LLM only needs an async `complete(prompt) -> str` method, so this
    works with ProductionLLMClient or any other client wrapping the same shape.
    """

    def __init__(
        self,
        retriever: Any,
        reranker: Any,
        llm: Any,
        n_candidates: int = 20,
        n_context: int = 5,
    ):
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
        self.n_candidates = n_candidates
        self.n_context = n_context

    async def answer(self, query: str) -> dict:
        # 1. Broad retrieval — 20 candidates from hybrid search
        candidates = self.retriever.search(query, top_k=self.n_candidates)
        if not candidates:
            return {"answer": "I don't know.", "sources": [], "context": []}

        # 2. Precision pass — Cohere reranker scores each candidate against the query
        texts = [d["text"] for d in candidates]
        reranked = self.reranker.rerank(query, texts, top_n=self.n_context)

        # 3. Build a grounded prompt + collect source attribution
        context = "\n\n---\n\n".join(r["text"] for r in reranked)
        sources = []
        for r in reranked:
            doc = candidates[r["original_rank"]]
            sources.append({
                "id": doc.get("id"),
                "source": doc.get("source"),
                "score": r["score"],
            })

        prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=query)
        answer = await self.llm.complete(prompt)

        return {
            "answer": answer,
            "sources": sources,
            "context": [r["text"] for r in reranked],
        }


# Backwards-compatible function form (matches the original spec signature).
async def rag_answer(query: str, retriever, reranker, llm) -> dict:
    """Thin wrapper around RAGPipeline.answer for ad-hoc use."""
    return await RAGPipeline(retriever, reranker, llm).answer(query)


# ---------------------------------------------------------------------------
# 10 evaluation questions covering the indexed corpus
# ---------------------------------------------------------------------------

EVAL_QUESTIONS = [
    "Who founded OpenAI?",
    "What is the architecture of BERT?",
    "When was the transformer model introduced?",
    "What is the difference between supervised and unsupervised learning?",
    "What programming paradigm does Python support?",
    "What is reinforcement learning?",
    "How does GPT-4 differ from earlier GPT models?",
    "What is the vanishing gradient problem?",
    "What is the role of self-attention in transformers?",
    "What are common applications of natural language processing?",
]


# ---------------------------------------------------------------------------
# CLI runner — full pipeline against the populated Pinecone index
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio
    from dotenv import load_dotenv
    from openai import OpenAI
    from pinecone import Pinecone

    # Local imports — these all live in the same src/ directory
    from indexer import build_wikipedia_corpus
    from retriever import HybridRetriever

    load_dotenv()

    print("Building corpus + retriever...")
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index("retrieval-pipeline")
    openai_client = OpenAI()
    docs = build_wikipedia_corpus()
    retriever = HybridRetriever(index, openai_client, docs)
    reranker = CohereReranker(api_key=os.environ["COHERE_API_KEY"])

    # Minimal sync LLM wrapper — uses chat.completions directly to keep this
    # script independent of production-llm-client. Swap in ProductionLLMClient
    # for budget gating, retries, etc.
    class SimpleLLM:
        async def complete(self, prompt: str) -> str:
            r = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
            )
            return r.choices[0].message.content

    pipeline = RAGPipeline(retriever, reranker, SimpleLLM())

    async def run_all():
        for q in EVAL_QUESTIONS:
            print(f"\n{'=' * 70}")
            print(f"Q: {q}")
            print(f"{'=' * 70}")
            result = await pipeline.answer(q)
            print(f"A: {result['answer']}")
            print(f"\nSources (top 3):")
            for s in result["sources"][:3]:
                print(f"  - {s['source']}  (score {s['score']:.3f})")

    asyncio.run(run_all())
