"""Keep passage vectors in a vector database (Qdrant) instead of a Python list.

By default the dense half of retrieval holds its vectors in memory and compares the query
with every one of them. ``QdrantDenseIndex`` stores them in a Qdrant collection instead and
asks the database for the nearest passages. It runs embedded in this process, on disk or in
memory, so there is no server to operate; point the same code at a Qdrant server when the
library outgrows one machine.

``HashingEmbedder`` is a dependency-free embedder for tests and for checking the wiring. It
hashes words into a fixed-size vector, so it matches shared words, not meaning. Use
``FastEmbedEmbedder`` (``AGENTRAG_EMBEDDER=fastembed``) for semantic retrieval.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

from .embeddings import Embedder
from .retrieval import HybridRetriever
from .text import tokenize


class HashingEmbedder:
    """Bag-of-words vectors by feature hashing. Offline and deterministic; not semantic."""

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions
        self.name = f"hashing-{dimensions}"

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in tokenize(text):
            digest = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")
            # The top bit picks the sign, so colliding words tend to cancel rather than add.
            vector[digest % self.dimensions] += 1.0 if digest >> 63 else -1.0
        return vector

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class QdrantDenseIndex:
    """Passage vectors in a Qdrant collection, with the interface retrieval expects.

    The collection is named after a fingerprint of the embedder and the passages, so a
    changed library or a different embedder gets a fresh collection instead of stale vectors.
    """

    def __init__(
        self,
        embedder: Embedder,
        texts: list[str],
        path: Path | None = None,
        *,
        candidates: int = 200,
    ) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, PointStruct, VectorParams
        except ImportError as exc:
            raise RuntimeError(
                "The vector database needs the 'vector' extra: pip install 'agentrag[vector]'"
            ) from exc

        self.embedder = embedder
        self.size = len(texts)
        self.candidates = candidates
        digest = hashlib.sha256(embedder.name.encode())
        for text in texts:
            digest.update(b"\x00" + text.encode("utf-8"))
        self.collection = f"passages_{digest.hexdigest()[:16]}"
        self.client = QdrantClient(path=str(path)) if path else QdrantClient(":memory:")

        if self.client.collection_exists(self.collection):
            if self.client.count(self.collection).count == self.size:
                return
            self.client.delete_collection(self.collection)
        if not texts:
            return
        vectors = embedder.embed_passages(texts)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
        )
        for start in range(0, len(vectors), 256):
            self.client.upsert(
                collection_name=self.collection,
                points=[
                    PointStruct(id=start + offset, vector=vector)
                    for offset, vector in enumerate(vectors[start:start + 256])
                ],
            )

    def similarities(self, query: str) -> list[float]:
        """Cosine similarity per passage position; passages outside the nearest set get -1."""
        scores = [-1.0] * self.size
        if not self.size:
            return scores
        hits = self.client.query_points(
            collection_name=self.collection,
            query=self.embedder.embed_query(query),
            limit=min(self.candidates, self.size),
        ).points
        for hit in hits:
            scores[int(hit.id)] = float(hit.score)
        return scores

    def close(self) -> None:
        self.client.close()


def use_vector_store(
    retriever: HybridRetriever, embedder: Embedder, path: Path | None = None
) -> QdrantDenseIndex:
    """Make a retriever take its dense ranking from a Qdrant collection."""
    index = QdrantDenseIndex(embedder, [chunk.text for chunk in retriever.index.chunks], path)
    retriever.dense = index
    return index
