"""
vec_search.py — Python API for CUDA Vector Similarity Search

This module provides a clean Python interface over the compiled CUDA kernels.
When the cuda_vec_search native extension is available, it uses GPU acceleration.
Falls back to numpy on CPU if CUDA is not available.

Usage:
    from vec_search import VectorDatabase

    db = VectorDatabase(dim=384)
    db.add(embeddings, metadata_list)
    results = db.search(query_embedding, top_k=5)
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Any, List

try:
    import cuda_vec_search as _cuda
    _HAS_CUDA = True
    print("[cuda-vec-search] Using CUDA GPU backend")
except ImportError:
    _HAS_CUDA = False
    print("[cuda-vec-search] CUDA not available, falling back to NumPy CPU")


@dataclass
class SearchResult:
    index: int
    score: float
    metadata: Any = None


class VectorDatabase:
    """
    In-memory vector database with CUDA-accelerated similarity search.

    Example:
        db = VectorDatabase(dim=384)

        # Index documents
        for i, (embedding, meta) in enumerate(zip(embeddings, metadata)):
            db.add_one(embedding, meta)

        # Search
        results = db.search(query_vec, top_k=5)
        for r in results:
            print(f"Score: {r.score:.4f} | {r.metadata}")
    """

    def __init__(self, dim: int = 384):
        self.dim = dim
        self._vectors: List[np.ndarray] = []
        self._metadata: List[Any] = []

    def add_one(self, vector: np.ndarray, metadata: Any = None) -> int:
        """Add a single vector. Returns its index."""
        v = np.asarray(vector, dtype=np.float32)
        if v.shape != (self.dim,):
            raise ValueError(f"Expected dim={self.dim}, got {v.shape}")
        norm = np.linalg.norm(v)
        if norm > 0:
            v = v / norm
        self._vectors.append(v)
        self._metadata.append(metadata)
        return len(self._vectors) - 1

    def add(self, vectors: np.ndarray, metadata_list: List[Any] = None) -> None:
        """Add a batch of vectors."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors[np.newaxis, :]
        if metadata_list is None:
            metadata_list = [None] * len(vectors)
        for v, m in zip(vectors, metadata_list):
            self.add_one(v, m)

    def search(self, query: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        """
        Find top-K most similar vectors to query using cosine similarity.

        Uses CUDA GPU if available, NumPy CPU otherwise.
        """
        if not self._vectors:
            return []

        query = np.asarray(query, dtype=np.float32)
        q_norm = np.linalg.norm(query)
        if q_norm > 0:
            query = query / q_norm

        db_matrix = np.stack(self._vectors)  # [M, D]
        top_k = min(top_k, len(self._vectors))

        if _HAS_CUDA:
            # GPU path: single kernel call for all similarities
            scores = _cuda.compute_cosine_similarity(query, db_matrix)
        else:
            # NumPy CPU path (vectorized — same algorithm, no GPU parallelism)
            scores = db_matrix @ query  # both normalized, so dot = cosine sim

        # Top-K selection
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        return [
            SearchResult(
                index=int(i),
                score=float(scores[i]),
                metadata=self._metadata[i],
            )
            for i in top_indices
        ]

    def batched_search(self, queries: np.ndarray, top_k: int = 5) -> List[List[SearchResult]]:
        """
        Batched top-K search for N queries simultaneously.
        Uses the CUDA batched kernel when GPU is available.
        """
        queries = np.asarray(queries, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries[np.newaxis, :]

        if not self._vectors:
            return [[] for _ in range(len(queries))]

        db_matrix = np.stack(self._vectors)
        top_k = min(top_k, len(self._vectors))

        if _HAS_CUDA:
            indices, scores = _cuda.top_k_search(queries, db_matrix, top_k)
        else:
            # Vectorized NumPy: compute all N×M similarities at once
            scores_matrix = queries @ db_matrix.T  # [N, M]
            N = len(queries)
            indices = np.argsort(scores_matrix, axis=1)[:, ::-1][:, :top_k]
            scores = np.take_along_axis(scores_matrix, indices, axis=1)

        results = []
        for n in range(len(queries)):
            row = [
                SearchResult(
                    index=int(indices[n, k]),
                    score=float(scores[n, k]),
                    metadata=self._metadata[int(indices[n, k])],
                )
                for k in range(top_k)
                if int(indices[n, k]) >= 0
            ]
            results.append(row)

        return results

    @property
    def size(self) -> int:
        return len(self._vectors)

    def __repr__(self) -> str:
        backend = "CUDA GPU" if _HAS_CUDA else "NumPy CPU"
        return f"VectorDatabase(size={self.size}, dim={self.dim}, backend={backend})"
