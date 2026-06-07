"""
Tests for HybridRetriever — no real Pinecone or OpenAI calls.

Strategy: build a small synthetic corpus, then verify each retrieval method
returns the right kind of results. BM25 should find exact lexical matches;
vector results are controlled by a stubbed Pinecone client; RRF math is
verified directly.

Run:
    pytest retrieval-pipeline/tests/test_retriever.py -v
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from retriever import HybridRetriever


# ---------------------------------------------------------------------------
# Synthetic corpus
# ---------------------------------------------------------------------------

CORPUS = [
    {"id": "d1", "text": "BERT is a transformer model pretrained on masked language modeling."},
    {"id": "d2", "text": "GPT-4 is a large language model developed by OpenAI."},
    {"id": "d3", "text": "ReLU is a popular activation function in deep neural networks."},
    {"id": "d4", "text": "Backpropagation computes gradients via the chain rule."},
    {"id": "d5", "text": "Transformers use self-attention to model long-range dependencies."},
]


# ---------------------------------------------------------------------------
# Stub clients
# ---------------------------------------------------------------------------

def fake_openai(embedding=None):
    """OpenAI stub that returns a fixed embedding regardless of input."""
    client = MagicMock()
    emb = embedding or [0.1] * 1536
    client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=emb)]
    )
    return client


def fake_pinecone_index(ranked_ids: list[str]):
    """Pinecone stub whose .query returns the given ids in order with decreasing scores."""
    index = MagicMock()
    matches = [
        {"id": doc_id, "score": 0.95 - i * 0.05, "metadata": {}}
        for i, doc_id in enumerate(ranked_ids)
    ]
    index.query.return_value = {"matches": matches}
    return index


# ---------------------------------------------------------------------------
# Vector search
# ---------------------------------------------------------------------------

def test_vector_search_embeds_the_query():
    openai = fake_openai()
    index = fake_pinecone_index(["d1", "d2"])
    r = HybridRetriever(index, openai, CORPUS)

    r.vector_search("anything", k=5)

    assert openai.embeddings.create.called
    assert openai.embeddings.create.call_args.kwargs["input"] == "anything"


def test_vector_search_returns_id_score_pairs():
    openai = fake_openai()
    index = fake_pinecone_index(["d3", "d5", "d1"])
    r = HybridRetriever(index, openai, CORPUS)

    hits = r.vector_search("anything", k=3)

    assert [doc_id for doc_id, _ in hits] == ["d3", "d5", "d1"]
    scores = [s for _, s in hits]
    assert scores[0] == pytest.approx(0.95)
    assert scores[1] == pytest.approx(0.90)
    assert scores[2] == pytest.approx(0.85)


# ---------------------------------------------------------------------------
# BM25 search
# ---------------------------------------------------------------------------

def test_bm25_finds_exact_keyword_match():
    """Querying 'BERT' should put d1 (the BERT doc) at the top."""
    openai = fake_openai()
    index = fake_pinecone_index([])
    r = HybridRetriever(index, openai, CORPUS)

    hits = r.bm25_search("BERT", k=5)

    assert hits[0][0] == "d1"


def test_bm25_returns_id_score_pairs_in_descending_score_order():
    openai = fake_openai()
    index = fake_pinecone_index([])
    r = HybridRetriever(index, openai, CORPUS)

    hits = r.bm25_search("ReLU activation function", k=5)

    # Top hit is d3 (it has all three terms)
    assert hits[0][0] == "d3"
    # Scores monotonically non-increasing
    scores = [s for _, s in hits]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))


def test_bm25_for_term_not_in_any_doc_returns_zero_scores():
    openai = fake_openai()
    index = fake_pinecone_index([])
    r = HybridRetriever(index, openai, CORPUS)

    hits = r.bm25_search("nonexistentwordzzz", k=3)

    assert all(score == 0 for _, score in hits)


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def test_rrf_combines_two_rankings():
    """Doc appearing in both rankings should score higher than either alone."""
    openai = fake_openai()
    index = fake_pinecone_index([])
    r = HybridRetriever(index, openai, CORPUS)

    ranking_a = [("d1", 1.0), ("d2", 0.5), ("d3", 0.1)]
    ranking_b = [("d2", 1.0), ("d4", 0.5), ("d3", 0.1)]

    fused = r.reciprocal_rank_fusion(ranking_a, ranking_b)
    fused_dict = dict(fused)

    # d2 is rank-1 in B and rank-2 in A -> should be at top
    # d3 is rank-3 in both -> should be in middle
    # d1 only in A, d4 only in B -> lower
    assert fused[0][0] == "d2"
    assert fused_dict["d2"] > fused_dict["d1"]
    assert fused_dict["d2"] > fused_dict["d4"]


def test_rrf_higher_rank_gets_higher_score():
    """RRF score should decrease monotonically with rank within a single ranking."""
    openai = fake_openai()
    index = fake_pinecone_index([])
    r = HybridRetriever(index, openai, CORPUS)

    ranking = [(f"d{i}", 0.0) for i in range(5)]
    fused = r.reciprocal_rank_fusion(ranking)
    scores = [s for _, s in fused]
    assert all(scores[i] > scores[i + 1] for i in range(len(scores) - 1))


def test_rrf_k_parameter_affects_score_magnitude():
    openai = fake_openai()
    index = fake_pinecone_index([])
    r = HybridRetriever(index, openai, CORPUS)

    ranking = [("d1", 0.0), ("d2", 0.0)]
    low_k = dict(r.reciprocal_rank_fusion(ranking, k=10))
    high_k = dict(r.reciprocal_rank_fusion(ranking, k=100))

    # Higher k → smaller absolute scores (dampens contribution)
    assert low_k["d1"] > high_k["d1"]


# ---------------------------------------------------------------------------
# Full search end-to-end
# ---------------------------------------------------------------------------

def test_search_returns_top_k_full_doc_dicts():
    openai = fake_openai()
    index = fake_pinecone_index(["d5", "d1", "d2", "d3", "d4"])
    r = HybridRetriever(index, openai, CORPUS)

    results = r.search("transformer", top_k=3)

    assert len(results) == 3
    # Each result should be a full doc dict with original keys plus rrf_score
    for doc in results:
        assert "id" in doc
        assert "text" in doc
        assert "rrf_score" in doc


def test_search_doc_in_both_rankings_wins():
    """When vector and BM25 both rank d1 high, d1 should win the fused ranking."""
    openai = fake_openai()
    # Vector ranks d1 first
    index = fake_pinecone_index(["d1", "d3", "d5"])
    r = HybridRetriever(index, openai, CORPUS)

    # BM25 of "BERT" also puts d1 first (CORPUS d1 mentions BERT)
    results = r.search("BERT", top_k=3)
    assert results[0]["id"] == "d1"
