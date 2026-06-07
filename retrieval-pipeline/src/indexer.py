"""
Pinecone indexer — embed text chunks and upsert into a Pinecone index.

Class-based so the Pinecone and OpenAI clients are injectable for tests
(no real API calls needed to verify batching, metadata, query shape, etc).

Setup:
    1. Sign up at https://pinecone.io — free tier gives 1 index + 100K vectors.
    2. Create an API key in the Pinecone console.
    3. Add to .env:
           PINECONE_API_KEY=...
           OPENAI_API_KEY=sk-...

    pip install pinecone-client openai tqdm wikipedia python-dotenv

Run (one-time build of a Wikipedia knowledge base):
    python retrieval-pipeline/src/indexer.py
"""

from __future__ import annotations

import os
from typing import Any, Iterable, Optional

from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"  # 1536 dims, $0.02/1M tokens
EMBEDDING_DIM = 1536


class Indexer:
    """Wrap Pinecone + OpenAI embeddings into a single class."""

    def __init__(
        self,
        index_name: str = "retrieval-pipeline",
        pinecone_client: Optional[Any] = None,
        openai_client: Optional[Any] = None,
    ) -> None:
        self.index_name = index_name
        self._pc = pinecone_client or self._default_pinecone()
        self._openai = openai_client or self._default_openai()
        # Lazy — only resolved when first used
        self._index: Optional[Any] = None

    # ---- client construction (lazy + injectable) --------------------------

    @staticmethod
    def _default_pinecone():
        from pinecone import Pinecone
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise RuntimeError("PINECONE_API_KEY not set. Add it to .env.")
        return Pinecone(api_key=api_key)

    @staticmethod
    def _default_openai():
        from openai import OpenAI
        return OpenAI()

    @property
    def index(self):
        if self._index is None:
            self._index = self._pc.Index(self.index_name)
        return self._index

    # ---- index lifecycle --------------------------------------------------

    def create_index_if_missing(
        self,
        dimension: int = EMBEDDING_DIM,
        metric: str = "cosine",
        cloud: str = "aws",
        region: str = "us-east-1",
    ) -> None:
        """Create the index if it doesn't exist. Safe to call repeatedly."""
        from pinecone import ServerlessSpec

        existing = {i["name"] for i in self._pc.list_indexes()}
        if self.index_name in existing:
            return
        self._pc.create_index(
            name=self.index_name,
            dimension=dimension,
            metric=metric,
            spec=ServerlessSpec(cloud=cloud, region=region),
        )

    # ---- embedding --------------------------------------------------------

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts. OpenAI accepts up to 2048 inputs per call."""
        response = self._openai.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
        )
        return [item.embedding for item in response.data]

    # ---- indexing ---------------------------------------------------------

    def index_documents(self, docs: list[dict], batch_size: int = 100) -> int:
        """Embed and upsert `docs` into the index. Returns count inserted.

        Each doc must have at least:
            id   : unique string
            text : the chunk to embed
        Any other keys (source, url, date, category, etc.) are stored as metadata.
        """
        # tqdm is optional — falls back to plain iterator if not installed
        try:
            from tqdm import tqdm
            iterator: Iterable = tqdm(
                range(0, len(docs), batch_size),
                desc="Indexing",
                unit="batch",
            )
        except ImportError:  # pragma: no cover
            iterator = range(0, len(docs), batch_size)

        total = 0
        for i in iterator:
            batch = docs[i:i + batch_size]
            texts = [d["text"] for d in batch]
            embeddings = self.embed_batch(texts)
            vectors = [
                {
                    "id": doc["id"],
                    "values": emb,
                    # Pinecone metadata must be flat scalars / lists of strings.
                    # `text` is stored too so query results are self-contained.
                    "metadata": {k: v for k, v in doc.items() if k != "id"},
                }
                for doc, emb in zip(batch, embeddings)
            ]
            self.index.upsert(vectors=vectors)
            total += len(vectors)
        return total

    # ---- query ------------------------------------------------------------

    def query(
        self,
        text: str,
        top_k: int = 5,
        filter: Optional[dict] = None,
    ) -> list[dict]:
        """Embed `text`, query the index, return top_k matches as plain dicts."""
        [embedding] = self.embed_batch([text])
        response = self.index.query(
            vector=embedding,
            top_k=top_k,
            include_metadata=True,
            filter=filter,
        )
        return [
            {
                "id": m["id"],
                "score": m["score"],
                "metadata": m.get("metadata", {}),
            }
            for m in response["matches"]
        ]

    def stats(self) -> dict:
        return self.index.describe_index_stats()


# ---------------------------------------------------------------------------
# CLI — build a Wikipedia knowledge base
# ---------------------------------------------------------------------------

TOPICS = [
    "Python (programming language)",
    "Machine learning",
    "Neural network",
    "Natural language processing",
    "Transformer (machine learning model)",
    "BERT (language model)",
    "GPT-4",
    "OpenAI",
    "Deep learning",
    "Reinforcement learning",
]


def build_wikipedia_corpus() -> list[dict]:
    """Pull each topic's article, chunk it, return flat list of docs."""
    import wikipedia

    # Import from sibling module — chunkers.py provides the splitter
    from chunkers import recursive_chunks

    docs: list[dict] = []
    for topic in TOPICS:
        try:
            page = wikipedia.page(topic, auto_suggest=False)
        except Exception as e:
            print(f"[skip] {topic}: {e}")
            continue
        chunks = recursive_chunks(page.content, size=512, overlap=50)
        for j, chunk in enumerate(chunks):
            docs.append({
                "id": f"{topic}-{j}",
                "text": chunk,
                "source": topic,
                "url": page.url,
            })
        print(f"[ok]   {topic}: {len(chunks)} chunks")
    return docs


if __name__ == "__main__":
    indexer = Indexer(index_name="retrieval-pipeline")
    indexer.create_index_if_missing()

    docs = build_wikipedia_corpus()
    print(f"\nIndexing {len(docs)} chunks...")
    inserted = indexer.index_documents(docs)
    print(f"Done. Inserted {inserted} vectors.")
    print(f"Index stats: {indexer.stats()}")
