"""Versioned recommender artifact contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy import sparse


@dataclass(slots=True)
class RecommenderArtifact:
    version: str
    item_ids: np.ndarray
    user_ids: np.ndarray
    titles: list[str]
    genres: list[str]
    user_factors: np.ndarray
    item_factors: np.ndarray
    popularity: np.ndarray
    content_matrix: sparse.csr_matrix
    seen_by_user: dict[int, list[int]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        item_count = len(self.item_ids)
        user_count = len(self.user_ids)
        if item_count == 0 or user_count == 0:
            raise ValueError("artifact cannot contain empty user or item mappings")
        if len(self.titles) != item_count or len(self.genres) != item_count:
            raise ValueError("catalogue metadata does not match item mapping")
        if self.item_factors.shape[0] != item_count:
            raise ValueError("item factor matrix does not match item mapping")
        if self.user_factors.shape[0] != user_count:
            raise ValueError("user factor matrix does not match user mapping")
        if self.popularity.shape != (item_count,):
            raise ValueError("popularity vector does not match item mapping")
        if self.content_matrix.shape[0] != item_count:
            raise ValueError("content feature matrix does not match item mapping")
        if not np.all(np.isfinite(self.user_factors)):
            raise ValueError("user factor matrix contains non-finite values")
        if not np.all(np.isfinite(self.item_factors)):
            raise ValueError("item factor matrix contains non-finite values")

    def save(self, path: str | Path) -> Path:
        self.validate()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target, compress=3)
        return target

    @classmethod
    def load(cls, path: str | Path) -> RecommenderArtifact:
        artifact = joblib.load(path)
        if not isinstance(artifact, cls):
            raise TypeError("file does not contain a RecommenderArtifact")
        artifact.validate()
        return artifact
