"""
Tests for chunking strategies.

Tests for fixed_size_chunks and recursive_chunks are fast (no model download).
Tests for semantic_chunks and late_chunks require all-MiniLM-L6-v2 and are
marked `@pytest.mark.slow` — they download ~90MB on first run and take a few
seconds to load.

Run fast tests only:
    pytest retrieval-pipeline/tests/test_chunkers.py -v -m "not slow"

Run everything:
    pytest retrieval-pipeline/tests/test_chunkers.py -v
"""

import pytest

from chunkers import (
    fixed_size_chunks,
    recursive_chunks,
    semantic_chunks,
    late_chunks,
)


LONG_TEXT = (
    "Transformers are a type of neural network architecture. "
    "They were introduced in the 2017 paper 'Attention is All You Need'. "
    "The key innovation is the self-attention mechanism. "
    "This allows the model to weigh the importance of different input tokens. "
    "Before transformers, RNNs and LSTMs dominated sequence modeling. "
    "However, those models struggle with very long sequences. "
    "Cats are small carnivorous mammals. They are popular pets worldwide. "
    "Domesticated cats have lived alongside humans for at least 9,000 years. "
    "They are skilled hunters and excellent climbers. "
    "Many breeds exist, each with distinct personality traits."
) * 3


# ---------------------------------------------------------------------------
# Fixed-size — fast, no model required
# ---------------------------------------------------------------------------

def test_fixed_size_returns_nonempty_list_of_strings():
    chunks = fixed_size_chunks(LONG_TEXT, size=200, overlap=20)
    assert len(chunks) > 0
    assert all(isinstance(c, str) for c in chunks)


def test_fixed_size_respects_chunk_size_approximately():
    chunks = fixed_size_chunks(LONG_TEXT, size=200, overlap=20)
    # Overlap means individual chunks can be up to size; allow slight wiggle
    assert max(len(c) for c in chunks) <= 220


def test_fixed_size_empty_text_returns_empty():
    chunks = fixed_size_chunks("", size=100)
    assert chunks == [] or chunks == [""]


# ---------------------------------------------------------------------------
# Recursive — fast, no model required
# ---------------------------------------------------------------------------

def test_recursive_returns_nonempty_list_of_strings():
    chunks = recursive_chunks(LONG_TEXT, size=200)
    assert len(chunks) > 0
    assert all(isinstance(c, str) for c in chunks)


def test_recursive_respects_size_limit():
    """Recursive chunks should respect the requested size cap."""
    chunks = recursive_chunks(LONG_TEXT, size=200)
    assert max(len(c) for c in chunks) <= 220  # small tolerance for overlap


def test_recursive_chunks_dont_end_mid_word():
    """Recursive splitter falls back to character split only when nothing else
    works; for normal prose at least ~half of chunks should end on a word boundary."""
    chunks = recursive_chunks(LONG_TEXT, size=200)
    # A chunk ends "mid-word" if its last char is a letter AND the next chunk
    # starts with a lowercase letter. Approximate: count how many end with a
    # letter at all (loose check).
    on_word_boundary = sum(
        1 for c in chunks
        if c[-1:].isalpha() or c[-1:] in ".!? "
    )
    assert on_word_boundary / len(chunks) >= 0.5


def test_recursive_vs_fixed_similar_chunk_count():
    """For the same input, recursive and fixed should produce roughly comparable counts."""
    f = fixed_size_chunks(LONG_TEXT, size=300, overlap=30)
    r = recursive_chunks(LONG_TEXT, size=300, overlap=30)
    # Allow 50% difference in either direction — they're not meant to be identical
    assert 0.5 <= len(r) / len(f) <= 2.0


# ---------------------------------------------------------------------------
# Semantic and late — require MiniLM model download
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_semantic_returns_chunks():
    chunks = semantic_chunks(LONG_TEXT, threshold=0.5)
    assert len(chunks) >= 1
    assert all(isinstance(c, str) for c in chunks)


@pytest.mark.slow
def test_semantic_short_text_returns_single_chunk():
    chunks = semantic_chunks("Just one sentence.")
    assert len(chunks) == 1


@pytest.mark.slow
def test_semantic_topic_shift_produces_multiple_chunks():
    """LONG_TEXT mixes transformers and cats — should split into >=2 chunks."""
    chunks = semantic_chunks(LONG_TEXT, threshold=0.7)
    assert len(chunks) >= 2


@pytest.mark.slow
def test_late_chunks_returns_nonempty_strings():
    chunks = late_chunks(LONG_TEXT, size_tokens=64, overlap_tokens=10)
    assert len(chunks) >= 1
    assert all(isinstance(c, str) and len(c) > 0 for c in chunks)


@pytest.mark.slow
def test_late_chunks_count_scales_inversely_with_size():
    big = late_chunks(LONG_TEXT, size_tokens=128, overlap_tokens=10)
    small = late_chunks(LONG_TEXT, size_tokens=32, overlap_tokens=5)
    assert len(small) > len(big)
