"""
HybridRetriever — combine dense vector search and sparse BM25, fuse via RRF.

Why hybrid:
    Vector search excels at semantic queries ("how do models understand context")
    but stumbles on exact tokens it didn't see in training ("ReLU activation").
    BM25 nails exact lexical matches but has zero notion of meaning. Reciprocal
    Rank Fusion (RRF) combines both rankings without needing to tune relative
    weights — it just averages each doc's reciprocal rank across the rankings.

Setup:
    pip install rank-bm25 numpy openai pinecone-client python-dotenv

Run (requires a populated Pinecone index — see indexer.py first):
    python retrieval-pipeline/src/retriever.py
"""

from __future__ import annotations

import os
from typing import Any, Iterable, Optional

import numpy as np
from rank_bm25 import BM25Okapi


EMBEDDING_MODEL = "text-embedding-3-small"


class HybridRetriever:
    """Hybrid dense+sparse retrieval with Reciprocal Rank Fusion."""

    def __init__(
        self,
        pinecone_index: Any,
        openai_client: Any,
        all_docs: list[dict],
    ) -> None:
        """
        all_docs : every doc that lives in the Pinecone index (or whatever
                   subset you want BM25 to score). Each dict must have:
                       id   : matches Pinecone vector id
                       text : the chunk text (used for BM25 tokenization)
        """
        self.index = pinecone_index
        self.openai = openai_client
        self.docs = all_docs
        # Build the in-memory BM25 index once. For small-to-mid corpora
        # (< ~1M chunks) this is fast and fits in memory.
        tokenized = [self._tokenize(d["text"]) for d in all_docs]
        self.bm25 = BM25Okapi(tokenized)

    # ----- the two underlying retrievers -----------------------------------

    def vector_search(self, query: str, k: int = 20) -> list[tuple[str, float]]:
        """Dense retrieval via Pinecone. Returns [(doc_id, score), ...]."""
        response = self.openai.embeddings.create(
            model=EMBEDDING_MODEL, input=query
        )
        embedding = response.data[0].embedding
        results = self.index.query(
            vector=embedding, top_k=k, include_metadata=False
        )
        matches = results["matches"] if isinstance(results, dict) else results.matches
        return [(self._match_id(m), self._match_score(m)) for m in matches]

    def bm25_search(self, query: str, k: int = 20) -> list[tuple[str, float]]:
        """Sparse retrieval via BM25. Returns [(doc_id, score), ...]."""
        tokens = self._tokenize(query)
        scores = self.bm25.get_scores(tokens)
        # argsort descending, take top k
        top_indices = np.argsort(scores)[::-1][:k]
        return [(self.docs[i]["id"], float(scores[i])) for i in top_indices]

    # ----- fusion ----------------------------------------------------------

    def reciprocal_rank_fusion(
        self,
        *rankings: Iterable[tuple[str, float]],
        k: int = 60,
    ) -> list[tuple[str, float]]:
        """Combine N rankings via RRF.

        For each doc, sum 1 / (k + rank) over every ranking it appears in.
        k=60 is the standard default from the original RRF paper (Cormack 2009)
        — it dampens the contribution of low-ranked items without zeroing them.
        """
        scores: dict[str, float] = {}
        for ranking in rankings:
            for rank, (doc_id, _score) in enumerate(ranking):
                # rank is 0-indexed here; +1 keeps the formula matching the paper
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: -x[1])

    # ----- public API ------------------------------------------------------

    def search(self, query: str, top_k: int = 5, n_per_method: int = 20) -> list[dict]:
        """Run both retrievers, fuse, return the top_k full doc objects."""
        vector_hits = self.vector_search(query, k=n_per_method)
        bm25_hits = self.bm25_search(query, k=n_per_method)
        fused = self.reciprocal_rank_fusion(vector_hits, bm25_hits)

        id_to_doc = {d["id"]: d for d in self.docs}
        out: list[dict] = []
        for doc_id, score in fused[:top_k]:
            doc = id_to_doc.get(doc_id)
            if doc is None:
                continue
            out.append({**doc, "rrf_score": score})
        return out

    # ----- helpers ---------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Very simple tokenizer. For non-English or domain-heavy corpora,
        swap in a real tokenizer (e.g., spaCy or BERT's WordPiece)."""
        return text.lower().split()

    @staticmethod
    def _match_id(m: Any) -> str:
        if isinstance(m, dict):
            return m["id"]
        return m.id

    @staticmethod
    def _match_score(m: Any) -> float:
        if isinstance(m, dict):
            return float(m["score"])
        return float(m.score)


# ---------------------------------------------------------------------------
# Comparison runner — vector-only vs BM25-only vs hybrid on 10 queries
# ---------------------------------------------------------------------------

# Five exact-keyword queries (BM25 should typically win) +
# five paraphrase/semantic queries (vector should typically win)
COMPARISON_QUERIES = [
    # Exact / lexical
    "BERT architecture",
    "GPT-4 parameters",
    "transformer attention head",
    "ReLU activation function",
    "backpropagation algorithm",
    # Semantic / paraphrase
    "how language models understand context",
    "what makes deep learning effective",
    "training neural networks with little data",
    "why are transformers better than RNNs",
    "the future of artificial intelligence",
]


def compare_methods(retriever: HybridRetriever, queries: list[str], top_k: int = 3) -> None:
    """Print top-k results from each retrieval method for every query."""
    id_to_doc = {d["id"]: d for d in retriever.docs}

    for q in queries:
        print(f"\n{'=' * 70}")
        print(f"Q: {q}")
        print(f"{'=' * 70}")

        v = retriever.vector_search(q, k=top_k)
        b = retriever.bm25_search(q, k=top_k)
        h = retriever.search(q, top_k=top_k)

        print(f"\nVector only:")
        for doc_id, score in v:
            snippet = id_to_doc.get(doc_id, {}).get("text", "")[:80]
            print(f"  [{score:.3f}] {doc_id}: {snippet}")

        print(f"\nBM25 only:")
        for doc_id, score in b:
            snippet = id_to_doc.get(doc_id, {}).get("text", "")[:80]
            print(f"  [{score:.3f}] {doc_id}: {snippet}")

        print(f"\nHybrid (RRF):")
        for doc in h:
            print(f"  [{doc['rrf_score']:.4f}] {doc['id']}: {doc['text'][:80]}")


def _load_corpus() -> list[dict]:
    """Rebuild the same Wikipedia chunks the indexer used so BM25 has the texts."""
    # Import here so importing retriever.py doesn't require the indexer's deps.
    from indexer import build_wikipedia_corpus
    return build_wikipedia_corpus()


if __name__ == "__main__":
    from dotenv import load_dotenv
    from openai import OpenAI
    from pinecone import Pinecone

    load_dotenv()

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index("retrieval-pipeline")
    openai_client = OpenAI()

    docs = _load_corpus()
    print(f"Loaded {len(docs)} docs for BM25\n")

    retriever = HybridRetriever(index, openai_client, docs)
    compare_methods(retriever, COMPARISON_QUERIES, top_k=3)
