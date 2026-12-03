"""FAISS vector store: one isolated index per document.

Keeping a separate index per document guarantees contents and citations can
never mix across documents; searching several documents queries each index
and merges results by score.

Public interface:
    - VectorStoreError
    - SearchResult(chunk, score)
    - DocumentIndex(doc_id, filename, chunks, embeddings)
        .search(query_vec, top_k, min_score) -> list[SearchResult]
    - VectorStore
        .add_document(doc_id, filename, chunks, embeddings)
        .remove_document(doc_id)
        .has_document(doc_id)
        .search(query_vec, doc_ids, top_k, min_score) -> list[SearchResult]
"""
from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np

from modules.text_chunker import Chunk


class VectorStoreError(Exception):
    pass


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity in [-1, 1]


class DocumentIndex:
    def __init__(
        self,
        doc_id: str,
        filename: str,
        chunks: list[Chunk],
        embeddings: np.ndarray,
    ):
        if len(chunks) == 0:
            raise VectorStoreError("Cannot build an index with no chunks.")
        embeddings = np.ascontiguousarray(embeddings, dtype="float32")
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise VectorStoreError(
                "Embeddings and chunks are out of sync "
                f"({embeddings.shape[0] if embeddings.ndim == 2 else '?'} vs {len(chunks)})."
            )
        self.doc_id = doc_id
        self.filename = filename
        self.chunks = list(chunks)
        try:
            self.index = faiss.IndexFlatIP(embeddings.shape[1])
            self.index.add(embeddings)
        except Exception as exc:
            raise VectorStoreError("Failed to build the FAISS index.") from exc
        if self.index.ntotal != len(self.chunks):
            raise VectorStoreError("Index and chunk metadata are out of sync.")

    def search(
        self, query_vec: np.ndarray, top_k: int = 5, min_score: float = 0.0
    ) -> list[SearchResult]:
        q = np.ascontiguousarray(query_vec, dtype="float32").reshape(1, -1)
        if q.shape[1] != self.index.d:
            raise VectorStoreError("Query embedding dimension does not match the index.")
        k = max(1, min(top_k, len(self.chunks)))
        try:
            scores, ids = self.index.search(q, k)
        except Exception as exc:
            raise VectorStoreError("Vector search failed.") from exc
        out: list[SearchResult] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0 or score < min_score:
                continue
            out.append(SearchResult(chunk=self.chunks[int(idx)], score=float(score)))
        return out


class VectorStore:
    def __init__(self) -> None:
        self._indexes: dict[str, DocumentIndex] = {}

    def add_document(
        self, doc_id: str, filename: str, chunks: list[Chunk], embeddings: np.ndarray
    ) -> None:
        self._indexes[doc_id] = DocumentIndex(doc_id, filename, chunks, embeddings)

    def remove_document(self, doc_id: str) -> None:
        self._indexes.pop(doc_id, None)

    def has_document(self, doc_id: str) -> bool:
        return doc_id in self._indexes

    def num_chunks(self, doc_id: str) -> int:
        idx = self._indexes.get(doc_id)
        return len(idx.chunks) if idx else 0

    def all_chunks(self, doc_id: str) -> list[Chunk]:
        idx = self._indexes.get(doc_id)
        return list(idx.chunks) if idx else []

    def search(
        self,
        query_vec: np.ndarray,
        doc_ids: list[str],
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        results: list[SearchResult] = []
        for doc_id in doc_ids:
            idx = self._indexes.get(doc_id)
            if idx is None:
                continue
            results.extend(idx.search(query_vec, top_k, min_score))
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]
