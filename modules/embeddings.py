"""Sentence-Transformers embeddings.

Public interface:
    - EmbeddingError
    - Embedder(model_name=None)
        .embed_documents(texts) -> np.ndarray  (float32, L2-normalised)
        .embed_query(text)      -> np.ndarray  shape (1, dim)
        .dimension
    - get_embedder() -> Embedder   (process-wide singleton, model loaded once)

Vectors are L2-normalised so inner product == cosine similarity.
The same Embedder is used for documents and queries.
"""
from __future__ import annotations

import threading

import numpy as np

from config.settings import settings


class EmbeddingError(Exception):
    """User-friendly embedding failure."""


class Embedder:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.embedding_model
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        except Exception as exc:
            raise EmbeddingError(
                f"The embedding model '{self.model_name}' could not be loaded. "
                "Check your internet connection (first run downloads the model) "
                "and the EMBEDDING_MODEL setting."
            ) from exc
        self.dimension = int(self._model.get_sentence_embedding_dimension())

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype="float32")
        try:
            vecs = self._model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError("Failed to generate document embeddings.") from exc
        return np.asarray(vecs, dtype="float32")

    def embed_query(self, text: str) -> np.ndarray:
        if not text or not text.strip():
            raise EmbeddingError("Cannot embed an empty question.")
        return self.embed_documents([text.strip()])


_lock = threading.Lock()
_instance: Embedder | None = None


def get_embedder() -> Embedder:
    """Load the model once per process."""
    global _instance
    with _lock:
        if _instance is None:
            _instance = Embedder()
        return _instance
