"""
Four chunking strategies for retrieval pipelines, compared side-by-side.

  1. fixed_size_chunks      — split on a hard character window
  2. recursive_chunks       — prefer natural breaks (paragraph > newline > sentence)
  3. semantic_chunks        — split where adjacent sentence embeddings diverge
  4. late_chunks            — split in token space; embeddings can be computed
                              from the whole document for contextual richness

What you'll see in the comparison runner:
    - fixed:     many small chunks, often cutting mid-word/sentence
    - recursive: similar count, but cleaner boundaries
    - semantic:  fewer, larger, topic-coherent chunks (count varies a lot)
    - late:      similar boundaries to fixed, but token-aligned

Setup:
    pip install langchain-text-splitters sentence-transformers numpy wikipedia
    # Optional (for late_chunks_with_embeddings):
    pip install torch transformers
"""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import numpy as np
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)


# ---------------------------------------------------------------------------
# Lazy singletons — only load models the first time they're needed
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _minilm():
    # Lazy import — sentence_transformers pulls in torch and is ~1GB on disk.
    # Importing it only when actually needed lets fixed/recursive chunkers
    # work in environments without the ML stack installed.
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


# ---------------------------------------------------------------------------
# Strategy 1 — Fixed-size (baseline)
# ---------------------------------------------------------------------------

def fixed_size_chunks(text: str, size: int = 512, overlap: int = 50) -> list[str]:
    """Split into windows of `size` characters with `overlap` of carry-over."""
    splitter = CharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separator="",  # truly fixed-size; "" means split anywhere
    )
    return splitter.split_text(text)


# ---------------------------------------------------------------------------
# Strategy 2 — Recursive (prefers natural breaks)
# ---------------------------------------------------------------------------

def recursive_chunks(text: str, size: int = 512, overlap: int = 50) -> list[str]:
    """Split on paragraphs first, then newlines, then sentences, then words.

    The recursive splitter tries each separator in order, falling back to
    the next when a chunk is still too big. This produces cleaner boundaries
    than fixed-size at almost no extra cost.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


# ---------------------------------------------------------------------------
# Strategy 3 — Semantic (split on topic shifts)
# ---------------------------------------------------------------------------

def semantic_chunks(text: str, threshold: float = 0.3) -> list[str]:
    """Split where adjacent sentence embeddings drop below `threshold` cosine sim.

    The threshold is sensitive. Too high → fragments. Too low → one giant chunk.
    0.3–0.5 is a reasonable starting range for MiniLM embeddings.
    """
    sentences = [s.strip() for s in text.split(". ") if s.strip()]
    if len(sentences) < 3:
        return [text]

    model = _minilm()
    embeddings = model.encode(sentences)

    chunks: list[str] = []
    current = [sentences[0]]
    for i in range(1, len(sentences)):
        a, b = embeddings[i - 1], embeddings[i]
        sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        if sim < threshold:
            chunks.append(". ".join(current))
            current = [sentences[i]]
        else:
            current.append(sentences[i])
    chunks.append(". ".join(current))
    return chunks


# ---------------------------------------------------------------------------
# Strategy 4 — Late chunking
# ---------------------------------------------------------------------------
#
# Reference: https://jina.ai/news/late-chunking-in-long-context-embedding-models/
#
# Traditional pipelines chunk text FIRST, then embed each chunk independently.
# Problem: a chunk containing "she went home" loses the antecedent "Marie Curie"
# that was in the previous chunk — the embedding has no context.
#
# Late chunking flips the order: embed the WHOLE document first to get
# context-aware token-level embeddings, THEN split those token embeddings
# into windows and mean-pool each window into a chunk embedding. The chunks
# themselves are still text spans; what changes is that their embeddings
# carry signal from neighbouring chunks.
#
# `late_chunks` below returns just the text spans (token-aligned). The fuller
# `late_chunks_with_embeddings` actually performs the late pooling.

def late_chunks(text: str, size_tokens: int = 128, overlap_tokens: int = 20) -> list[str]:
    """Token-aligned chunking — boundaries at exact token offsets.

    Returns just the chunk texts. The "lateness" — embedding the full doc
    then pooling per window — happens in `late_chunks_with_embeddings`.
    """
    tokenizer = _minilm().tokenizer
    token_ids = tokenizer.encode(text, add_special_tokens=False)

    chunks: list[str] = []
    step = max(1, size_tokens - overlap_tokens)
    for i in range(0, len(token_ids), step):
        window = token_ids[i:i + size_tokens]
        if not window:
            break
        chunks.append(tokenizer.decode(window, skip_special_tokens=True))
    return chunks


def late_chunks_with_embeddings(
    text: str,
    size_tokens: int = 128,
    overlap_tokens: int = 20,
) -> Tuple[list[str], np.ndarray]:
    """Full late-chunking implementation: embed → split → pool.

    Returns (chunk_texts, chunk_embeddings) where chunk_embeddings[i] is the
    mean of the per-token embeddings inside chunk i, computed from a single
    forward pass over the whole document.

    Note: MiniLM-L6 has a 256-token context window. For texts longer than that,
    swap _minilm() for a long-context embedding model like jina-embeddings-v2.
    """
    model = _minilm()
    tokenizer = model.tokenizer

    # Tokenize the whole doc; truncation only if it exceeds the model's window.
    encoding = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    input_ids = encoding["input_ids"][0]

    # Get per-token hidden states by hooking into the underlying transformer.
    import torch  # local import — torch is heavy

    with torch.no_grad():
        outputs = model[0].auto_model(**{k: v for k, v in encoding.items()})
        token_embeddings = outputs.last_hidden_state[0]  # (n_tokens, dim)

    chunks: list[str] = []
    chunk_embs: list[np.ndarray] = []
    step = max(1, size_tokens - overlap_tokens)
    n = token_embeddings.shape[0]
    for i in range(0, n, step):
        end = min(i + size_tokens, n)
        if end <= i:
            break
        window_ids = input_ids[i:end]
        chunks.append(tokenizer.decode(window_ids, skip_special_tokens=True))
        chunk_embs.append(token_embeddings[i:end].mean(dim=0).numpy())

    return chunks, np.array(chunk_embs)


# ---------------------------------------------------------------------------
# Comparison runner — `python chunkers.py`
# ---------------------------------------------------------------------------

def compare_on_text(text: str) -> None:
    """Run all 4 strategies on `text` and print summary stats."""
    strategies = [
        ("fixed",     fixed_size_chunks),
        ("recursive", recursive_chunks),
        ("semantic",  semantic_chunks),
        ("late",      late_chunks),
    ]
    print(f"Source text: {len(text)} chars")
    print(f"{'strategy':10s} | {'count':>5s} | {'avg chars':>9s} | {'min':>5s} | {'max':>5s}")
    print("-" * 50)
    for name, fn in strategies:
        chunks = fn(text)
        sizes = [len(c) for c in chunks]
        print(
            f"{name:10s} | {len(chunks):>5d} | "
            f"{sum(sizes) // len(sizes):>9d} | "
            f"{min(sizes):>5d} | {max(sizes):>5d}"
        )


if __name__ == "__main__":
    import wikipedia

    article = wikipedia.page("Transformer (machine learning model)")
    text = article.content[:5000]
    compare_on_text(text)
