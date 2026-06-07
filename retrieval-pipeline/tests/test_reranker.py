"""
Tests for CohereReranker + RAGPipeline — no real Cohere or LLM calls.

Run:
    pytest retrieval-pipeline/tests/test_reranker.py -v
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from reranker import CohereReranker, RAGPipeline, RAG_PROMPT_TEMPLATE, rag_answer


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------

def fake_cohere(reranked_order: list[int], scores: list[float] = None):
    """Cohere stub whose rerank() returns documents in the given index order."""
    client = MagicMock()
    results = []
    for i, idx in enumerate(reranked_order):
        s = scores[i] if scores else 1.0 - i * 0.1
        results.append(SimpleNamespace(index=idx, relevance_score=s))
    client.rerank.return_value = SimpleNamespace(results=results)
    return client


def fake_retriever(docs: list[dict]):
    """Retriever stub that returns a fixed list of docs."""
    r = MagicMock()
    r.search.return_value = docs
    return r


def fake_llm(answer: str = "synthesized answer"):
    """LLM stub with an async complete() method."""
    llm = MagicMock()

    async def complete(prompt: str) -> str:
        complete.last_prompt = prompt
        return answer

    complete.last_prompt = None
    llm.complete = complete
    return llm


# ---------------------------------------------------------------------------
# CohereReranker
# ---------------------------------------------------------------------------

def test_reranker_calls_cohere_with_correct_model():
    co = fake_cohere(reranked_order=[1, 0])
    rer = CohereReranker(cohere_client=co)

    rer.rerank("query", ["doc a", "doc b"], top_n=2)

    assert co.rerank.call_args.kwargs["model"] == "rerank-english-v3.0"
    assert co.rerank.call_args.kwargs["query"] == "query"


def test_reranker_returns_docs_in_new_order():
    """If Cohere puts doc[1] first, the result should reflect that."""
    co = fake_cohere(reranked_order=[1, 0], scores=[0.9, 0.5])
    rer = CohereReranker(cohere_client=co)

    out = rer.rerank("query", ["alpha doc", "beta doc"], top_n=2)

    assert out[0]["text"] == "beta doc"
    assert out[0]["score"] == 0.9
    assert out[0]["original_rank"] == 1
    assert out[1]["text"] == "alpha doc"
    assert out[1]["original_rank"] == 0


def test_reranker_clamps_top_n_to_document_count():
    """Asking for top_n=10 when only 3 docs exist should pass 3 to Cohere."""
    co = fake_cohere(reranked_order=[0, 1, 2])
    rer = CohereReranker(cohere_client=co)

    rer.rerank("q", ["x", "y", "z"], top_n=10)

    assert co.rerank.call_args.kwargs["top_n"] == 3


# ---------------------------------------------------------------------------
# RAGPipeline
# ---------------------------------------------------------------------------

CANDIDATES = [
    {"id": "doc-0", "text": "Paris is the capital of France.", "source": "wiki:france"},
    {"id": "doc-1", "text": "France is in Europe.", "source": "wiki:france"},
    {"id": "doc-2", "text": "The Eiffel Tower is in Paris.", "source": "wiki:paris"},
    {"id": "doc-3", "text": "Croissants are popular in France.", "source": "wiki:food"},
    {"id": "doc-4", "text": "French is the official language.", "source": "wiki:france"},
]


@pytest.mark.asyncio
async def test_rag_pipeline_full_chain():
    retr = fake_retriever(CANDIDATES)
    # Cohere reorders: candidate index 0 stays top, then 2, then 4
    co = fake_cohere(reranked_order=[0, 2, 4])
    rer = CohereReranker(cohere_client=co)
    llm = fake_llm(answer="Paris.")

    pipe = RAGPipeline(retr, rer, llm, n_context=3)
    result = await pipe.answer("What is the capital of France?")

    assert result["answer"] == "Paris."
    # Three sources came through, matching the reranked top-3
    assert len(result["sources"]) == 3
    assert result["sources"][0]["id"] == "doc-0"
    assert result["sources"][1]["id"] == "doc-2"
    assert result["sources"][2]["id"] == "doc-4"


@pytest.mark.asyncio
async def test_rag_prompt_includes_retrieved_context():
    retr = fake_retriever(CANDIDATES)
    co = fake_cohere(reranked_order=[0])
    rer = CohereReranker(cohere_client=co)
    llm = fake_llm()

    pipe = RAGPipeline(retr, rer, llm, n_context=1)
    await pipe.answer("anything")

    prompt = llm.complete.last_prompt
    assert "Paris is the capital of France." in prompt
    assert "anything" in prompt          # question is in the prompt
    assert "I don't know" in prompt      # template's fallback instruction


@pytest.mark.asyncio
async def test_rag_pipeline_handles_empty_retrieval_gracefully():
    """Edge case: retriever returns no candidates → LLM should not be called."""
    retr = fake_retriever([])
    co = fake_cohere(reranked_order=[])
    rer = CohereReranker(cohere_client=co)
    llm = fake_llm()

    pipe = RAGPipeline(retr, rer, llm)
    result = await pipe.answer("query")

    assert result["answer"] == "I don't know."
    assert result["sources"] == []
    assert llm.complete.last_prompt is None  # LLM never invoked


@pytest.mark.asyncio
async def test_rag_pipeline_passes_n_candidates_to_retriever():
    retr = fake_retriever(CANDIDATES)
    co = fake_cohere(reranked_order=[0])
    rer = CohereReranker(cohere_client=co)
    llm = fake_llm()

    pipe = RAGPipeline(retr, rer, llm, n_candidates=20)
    await pipe.answer("query")

    assert retr.search.call_args.kwargs["top_k"] == 20


@pytest.mark.asyncio
async def test_rag_answer_function_form_works():
    """The standalone rag_answer() helper should match RAGPipeline.answer."""
    retr = fake_retriever(CANDIDATES)
    co = fake_cohere(reranked_order=[1, 3])
    rer = CohereReranker(cohere_client=co)
    llm = fake_llm(answer="some answer")

    result = await rag_answer("what?", retr, rer, llm)

    assert result["answer"] == "some answer"
    assert len(result["sources"]) == 2


# ---------------------------------------------------------------------------
# Prompt template sanity
# ---------------------------------------------------------------------------

def test_prompt_template_has_required_anchors():
    """The prompt template should reference 'context', 'question', and the
    'I don't know' fallback instruction. Refactoring the template should
    flag this test if any anchor disappears."""
    assert "{context}" in RAG_PROMPT_TEMPLATE
    assert "{question}" in RAG_PROMPT_TEMPLATE
    assert "I don't know" in RAG_PROMPT_TEMPLATE
    assert "Context:" in RAG_PROMPT_TEMPLATE
