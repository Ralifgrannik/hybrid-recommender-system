"""Hybrid candidate generation, score blending and diversity reranking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from recommender.artifacts import RecommenderArtifact
from recommender.reranking import mmr_rerank
from recommender.retrieval import VectorIndex


@dataclass(frozen=True, slots=True)
class Recommendation:
    item_id: int
    title: str
    genres: list[str]
    score: float
    reason: str


class HybridRecommender:
    """Blend collaborative, content and popularity signals at inference time."""

    def __init__(
        self,
        artifact: RecommenderArtifact,
        collaborative_weight: float = 0.55,
        content_weight: float = 0.25,
        popularity_weight: float = 0.20,
    ) -> None:
        artifact.validate()
        self.artifact = artifact
        self.weights = np.array(
            [collaborative_weight, content_weight, popularity_weight], dtype=np.float32
        )
        if np.any(self.weights < 0) or self.weights.sum() <= 0:
            raise ValueError("hybrid weights must be non-negative and have a positive sum")
        self.weights /= self.weights.sum()
        self.user_to_index = {
            int(user_id): index for index, user_id in enumerate(artifact.user_ids)
        }
        self.item_to_index = {
            int(item_id): index for index, item_id in enumerate(artifact.item_ids)
        }
        self.vector_index = VectorIndex(artifact.item_factors)

    @property
    def model_version(self) -> str:
        return self.artifact.version

    @property
    def retrieval_backend(self) -> str:
        return self.vector_index.backend

    def recommend(
        self,
        user_id: int,
        limit: int = 10,
        candidate_pool: int | None = None,
        relevance_weight: float = 0.85,
        preferred_genres: list[str] | None = None,
    ) -> list[Recommendation]:
        if limit <= 0:
            return []
        item_count = len(self.artifact.item_ids)
        pool_size = min(candidate_pool or max(limit * 10, 100), item_count)
        user_index = self.user_to_index.get(int(user_id))
        seen = set(self.artifact.seen_by_user.get(int(user_id), []))

        collaborative = np.zeros(item_count, dtype=np.float32)
        content = self._content_scores(seen, preferred_genres)
        popularity = self._minmax(self.artifact.popularity)
        source_candidates: set[int] = set()

        if user_index is not None:
            indices, scores = self.vector_index.search(
                self.artifact.user_factors[user_index], pool_size + len(seen)
            )
            collaborative[indices] = self._minmax(scores)
            source_candidates.update(map(int, indices))

        source_candidates.update(self._top_indices(content, pool_size))
        source_candidates.update(self._top_indices(popularity, pool_size))
        source_candidates.difference_update(seen)

        if not source_candidates:
            return []
        candidates = np.array(sorted(source_candidates), dtype=np.int64)
        blended = (
            self.weights[0] * collaborative
            + self.weights[1] * content
            + self.weights[2] * popularity
        )
        ordered = candidates[np.argsort(-blended[candidates])]
        reranked = mmr_rerank(
            ordered,
            blended,
            self.artifact.genres,
            min(limit, len(ordered)),
            relevance_weight,
        )

        recommendations = []
        for index in reranked:
            signals = np.array(
                [
                    self.weights[0] * collaborative[index],
                    self.weights[1] * content[index],
                    self.weights[2] * popularity[index],
                ]
            )
            reason = ("collaborative", "content", "popular")[int(np.argmax(signals))]
            recommendations.append(
                Recommendation(
                    item_id=int(self.artifact.item_ids[index]),
                    title=self.artifact.titles[index],
                    genres=self.artifact.genres[index].split("|"),
                    score=round(float(blended[index]), 6),
                    reason=reason,
                )
            )
        return recommendations

    def _content_scores(self, seen: set[int], preferred_genres: list[str] | None) -> np.ndarray:
        if seen:
            profile = np.asarray(self.artifact.content_matrix[list(seen)].mean(axis=0)).ravel()
            scores = np.asarray(self.artifact.content_matrix @ profile).ravel()
            return self._minmax(scores)
        if preferred_genres:
            preferences = {genre.casefold() for genre in preferred_genres}
            scores = np.array(
                [
                    len({genre.casefold() for genre in raw.split("|")} & preferences)
                    / max(len(preferences), 1)
                    for raw in self.artifact.genres
                ],
                dtype=np.float32,
            )
            return self._minmax(scores)
        return np.zeros(len(self.artifact.item_ids), dtype=np.float32)

    @staticmethod
    def _minmax(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        if values.size == 0:
            return values
        minimum = float(np.min(values))
        maximum = float(np.max(values))
        if maximum - minimum <= 1e-12:
            return np.zeros_like(values)
        return (values - minimum) / (maximum - minimum)

    @staticmethod
    def _top_indices(scores: np.ndarray, limit: int) -> set[int]:
        limit = min(limit, scores.size)
        if limit == 0 or not np.any(scores > 0):
            return set()
        indices = np.argpartition(-scores, limit - 1)[:limit]
        return set(map(int, indices))
