"""Dense-vector retrieval with an optional Faiss backend."""

from __future__ import annotations

import numpy as np


class VectorIndex:
    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.backend = "numpy"
        self._index = None
        try:
            import faiss

            self._index = faiss.IndexFlatIP(self.vectors.shape[1])
            self._index.add(self.vectors)
            self.backend = "faiss"
        except ImportError:
            self._index = None

    def search(self, query: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
        query_matrix = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        limit = min(max(limit, 0), len(self.vectors))
        if limit == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
        if self._index is not None:
            scores, indices = self._index.search(query_matrix, limit)
            return indices[0].astype(np.int64), scores[0]
        scores = self.vectors @ query_matrix[0]
        indices = np.argpartition(-scores, limit - 1)[:limit]
        indices = indices[np.argsort(-scores[indices])]
        return indices, scores[indices]
