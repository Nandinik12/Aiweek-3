"""
Tests for Indexer — no real Pinecone or OpenAI calls.

The Indexer class accepts injected `pinecone_client` and `openai_client`
parameters so we can hand it stub objects that record what was called.

Run:
    pytest retrieval-pipeline/tests/test_indexer.py -v
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from indexer import EMBEDDING_DIM, EMBEDDING_MODEL, Indexer


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

def fake_openai(embed_dim: int = EMBEDDING_DIM):
    """OpenAI stub that returns deterministic fake embeddings."""
    client = MagicMock()

    def embeddings_create(model, input):
        # one fake embedding per input text
        data = [SimpleNamespace(embedding=[float(i)] * embed_dim) for i in range(len(input))]
        return SimpleNamespace(data=data)

    client.embeddings.create.side_effect = embeddings_create
    return client


def fake_pinecone():
    """Pinecone stub with a Mock index attached."""
    pc = MagicMock()
    index = MagicMock()
    index.query.return_value = {
        "matches": [
            {"id": "doc-0", "score": 0.95, "metadata": {"text": "first hit"}},
            {"id": "doc-1", "score": 0.81, "metadata": {"text": "second hit"}},
        ]
    }
    pc.Index.return_value = index
    return pc, index


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def test_embed_batch_uses_correct_model():
    pc, _ = fake_pinecone()
    openai = fake_openai()
    idx = Indexer(pinecone_client=pc, openai_client=openai)

    idx.embed_batch(["hello", "world"])

    call = openai.embeddings.create.call_args
    assert call.kwargs["model"] == EMBEDDING_MODEL


def test_embed_batch_returns_one_embedding_per_input():
    pc, _ = fake_pinecone()
    openai = fake_openai()
    idx = Indexer(pinecone_client=pc, openai_client=openai)

    result = idx.embed_batch(["a", "b", "c"])

    assert len(result) == 3
    assert len(result[0]) == EMBEDDING_DIM


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------

def test_index_documents_calls_upsert():
    pc, index = fake_pinecone()
    openai = fake_openai()
    idx = Indexer(pinecone_client=pc, openai_client=openai)

    docs = [
        {"id": "d1", "text": "alpha", "source": "wiki"},
        {"id": "d2", "text": "beta", "source": "wiki"},
    ]
    inserted = idx.index_documents(docs)

    assert inserted == 2
    assert index.upsert.called
    vectors = index.upsert.call_args.kwargs["vectors"]
    assert len(vectors) == 2
    assert vectors[0]["id"] == "d1"
    assert vectors[1]["id"] == "d2"


def test_index_documents_preserves_metadata():
    pc, index = fake_pinecone()
    openai = fake_openai()
    idx = Indexer(pinecone_client=pc, openai_client=openai)

    idx.index_documents([{
        "id": "x1",
        "text": "the text",
        "source": "wiki",
        "url": "https://example.com",
    }])

    vec = index.upsert.call_args.kwargs["vectors"][0]
    # `id` should NOT be in metadata (it's the top-level vector id)
    assert "id" not in vec["metadata"]
    # Everything else is preserved
    assert vec["metadata"]["source"] == "wiki"
    assert vec["metadata"]["url"] == "https://example.com"
    assert vec["metadata"]["text"] == "the text"


def test_index_documents_batches_by_batch_size():
    """500 docs at batch_size=100 should produce 5 upsert calls."""
    pc, index = fake_pinecone()
    openai = fake_openai()
    idx = Indexer(pinecone_client=pc, openai_client=openai)

    docs = [{"id": f"d{i}", "text": f"text {i}"} for i in range(500)]
    idx.index_documents(docs, batch_size=100)

    assert index.upsert.call_count == 5


def test_index_documents_empty_list_does_nothing():
    pc, index = fake_pinecone()
    openai = fake_openai()
    idx = Indexer(pinecone_client=pc, openai_client=openai)

    inserted = idx.index_documents([])

    assert inserted == 0
    assert not index.upsert.called


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------

def test_query_embeds_the_query_text():
    pc, index = fake_pinecone()
    openai = fake_openai()
    idx = Indexer(pinecone_client=pc, openai_client=openai)

    idx.query("what is X?", top_k=3)

    # embed_batch was called once with the query text
    assert openai.embeddings.create.called
    inputs = openai.embeddings.create.call_args.kwargs["input"]
    assert inputs == ["what is X?"]


def test_query_passes_top_k_to_pinecone():
    pc, index = fake_pinecone()
    openai = fake_openai()
    idx = Indexer(pinecone_client=pc, openai_client=openai)

    idx.query("anything", top_k=7)

    assert index.query.call_args.kwargs["top_k"] == 7


def test_query_returns_clean_dicts():
    pc, _ = fake_pinecone()
    openai = fake_openai()
    idx = Indexer(pinecone_client=pc, openai_client=openai)

    hits = idx.query("anything", top_k=2)

    assert len(hits) == 2
    assert {"id", "score", "metadata"} == set(hits[0].keys())
    assert hits[0]["score"] == 0.95
    assert hits[1]["id"] == "doc-1"


def test_query_passes_filter_to_pinecone():
    pc, index = fake_pinecone()
    openai = fake_openai()
    idx = Indexer(pinecone_client=pc, openai_client=openai)

    idx.query("anything", filter={"source": "wiki"})

    assert index.query.call_args.kwargs["filter"] == {"source": "wiki"}
