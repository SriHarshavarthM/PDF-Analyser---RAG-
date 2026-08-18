"""
Embedder — Generate dense vector embeddings using sentence-transformers.

Wraps the SentenceTransformer model in a singleton-like pattern so the
model is loaded once and reused across calls.
"""

from __future__ import annotations

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

import config


class Embedder:
    """
    Thin wrapper around a SentenceTransformer model.

    Usage
    -----
    >>> emb = Embedder()
    >>> vectors = emb.encode(["hello world", "foo bar"])
    >>> vectors.shape
    (2, 384)
    """

    _instance: "Embedder | None" = None

    def __new__(cls, model_name: str = config.EMBEDDING_MODEL) -> "Embedder":
        """Singleton: reuse the same model instance across the app."""
        if cls._instance is None or cls._instance._model_name != model_name:
            instance = super().__new__(cls)
            instance._model_name = model_name
            instance._model = SentenceTransformer(model_name, device=config.DEVICE)
            cls._instance = instance
        return cls._instance

    # ── public API ──────────────────────────────────────────────

    def encode(
        self,
        texts: List[str],
        batch_size: int = 64,
        show_progress: bool = False,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Encode a list of strings into dense vectors.

        Parameters
        ----------
        texts : list[str]
            The texts to embed.
        batch_size : int
            Batch size for encoding.
        show_progress : bool
            Whether to show a progress bar.
        normalize : bool
            L2-normalize vectors (required for cosine similarity via inner product).

        Returns
        -------
        np.ndarray of shape (len(texts), embedding_dim)
        """
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def encode_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """Encode a single query string. Returns shape (1, dim)."""
        return self.encode([query], normalize=normalize)

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        return self._model.get_embedding_dimension()

    @property
    def model_name(self) -> str:
        return self._model_name
