"""Small, dependency-light implicit-feedback ALS implementation.

The implementation follows the confidence-weighted formulation from Hu,
Koren and Volinsky and is deliberately explicit for educational value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse


@dataclass(slots=True)
class ImplicitALS:
    factors: int = 32
    regularization: float = 0.08
    alpha: float = 20.0
    iterations: int = 8
    random_state: int = 42

    user_factors_: np.ndarray | None = None
    item_factors_: np.ndarray | None = None
    interactions_: sparse.csr_matrix | None = None

    def fit(self, interactions: sparse.spmatrix) -> ImplicitALS:
        matrix = sparse.csr_matrix(interactions, dtype=np.float64)
        if matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise ValueError("interactions must contain at least one user and one item")
        if matrix.nnz == 0:
            raise ValueError("interactions must contain at least one positive event")
        if np.any(matrix.data < 0):
            raise ValueError("implicit interaction strengths cannot be negative")

        rng = np.random.default_rng(self.random_state)
        scale = 1.0 / max(self.factors, 1)
        users = rng.normal(0.0, scale, size=(matrix.shape[0], self.factors))
        items = rng.normal(0.0, scale, size=(matrix.shape[1], self.factors))

        for _ in range(self.iterations):
            users = self._least_squares(matrix, items)
            items = self._least_squares(matrix.T.tocsr(), users)

        self.user_factors_ = users.astype(np.float32)
        self.item_factors_ = items.astype(np.float32)
        self.interactions_ = matrix
        return self

    def _least_squares(
        self, confidence_source: sparse.csr_matrix, fixed_factors: np.ndarray
    ) -> np.ndarray:
        gram = fixed_factors.T @ fixed_factors
        regularizer = np.eye(self.factors) * self.regularization
        solved = np.zeros((confidence_source.shape[0], self.factors), dtype=np.float64)

        for row_index in range(confidence_source.shape[0]):
            row = confidence_source.getrow(row_index)
            indices = row.indices
            if indices.size == 0:
                continue
            selected = fixed_factors[indices]
            confidence = 1.0 + self.alpha * row.data
            adjusted = confidence - 1.0
            normal_matrix = gram + (selected.T * adjusted) @ selected + regularizer
            target = selected.T @ confidence
            solved[row_index] = np.linalg.solve(normal_matrix, target)
        return solved

    def score_user(self, user_index: int) -> np.ndarray:
        self._require_fitted()
        if not 0 <= user_index < self.user_factors_.shape[0]:
            raise IndexError("user_index is outside the trained user matrix")
        return self.item_factors_ @ self.user_factors_[user_index]

    def recommend(self, user_index: int, limit: int = 10) -> np.ndarray:
        scores = self.score_user(user_index).copy()
        if self.interactions_ is not None:
            scores[self.interactions_.getrow(user_index).indices] = -np.inf
        limit = min(max(limit, 0), scores.size)
        if limit == 0:
            return np.array([], dtype=np.int64)
        candidates = np.argpartition(-scores, limit - 1)[:limit]
        return candidates[np.argsort(-scores[candidates])]

    def _require_fitted(self) -> None:
        if self.user_factors_ is None or self.item_factors_ is None:
            raise RuntimeError("fit must be called before inference")
