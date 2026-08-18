"""
Vector Store — FAISS-based vector index for fast similarity search.

Stores chunk embeddings in a FAISS IndexFlatIP (inner product) index.
Because embeddings are L2-normalized, inner-product search is equivalent
to cosine similarity, giving us the best of both worlds: speed + quality.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import faiss

from .pdf_processor import TextChunk
import config


class VectorStore:
    """
    In-memory FAISS vector store with metadata tracking.

    Usage
    -----
    >>> store = VectorStore(dimension=384)
    >>> store.add(chunks, embeddings)
    >>> results = store.search(query_embedding, top_k=3)
    """

    def __init__(self, dimension: int = config.EMBEDDING_DIMENSION):
        self.dimension = dimension
        self._index: faiss.IndexFlatIP = faiss.IndexFlatIP(dimension)
        self._chunks: List[TextChunk] = []

    # ── Mutation ────────────────────────────────────────────────

    def add(self, chunks: List[TextChunk], embeddings: np.ndarray) -> None:
        """
        Add chunk embeddings to the index.

        Parameters
        ----------
        chunks : list[TextChunk]
            The text chunks (metadata kept in parallel with index IDs).
        embeddings : np.ndarray, shape (n, dimension)
            Corresponding embedding vectors (must be float32, L2-normalized).
        """
        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks vs {embeddings.shape[0]} embeddings"
            )
        self._index.add(embeddings)
        self._chunks.extend(chunks)

    def clear(self) -> None:
        """Remove all vectors and metadata."""
        self._index.reset()
        self._chunks.clear()

    # ── Query ───────────────────────────────────────────────────

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = config.TOP_K,
    ) -> List[dict]:
        """
        Retrieve the top-k most similar chunks.

        Parameters
        ----------
        query_embedding : np.ndarray, shape (1, dimension)
        top_k : int

        Returns
        -------
        list[dict]
            Each dict contains:
            - "chunk": TextChunk
            - "score": float (cosine similarity, 0-1)
            - "rank": int (1-based)
        """
        if self._index.ntotal == 0:
            return []

        # Clamp top_k to available vectors
        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(query_embedding, k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx == -1:
                continue
            results.append(
                {
                    "chunk": self._chunks[idx],
                    "score": float(score),
                    "rank": rank,
                }
            )
        return results

    # ── Info ────────────────────────────────────────────────────

    @property
    def total_vectors(self) -> int:
        return self._index.ntotal

    @property
    def is_empty(self) -> bool:
        return self._index.ntotal == 0
