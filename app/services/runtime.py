from __future__ import annotations

from pathlib import Path
from threading import RLock

from recommender.artifacts import RecommenderArtifact
from recommender.hybrid import HybridRecommender, Recommendation


class RecommenderRuntime:
    def __init__(self, artifact_path: str | Path) -> None:
        self.artifact_path = Path(artifact_path)
        self._model: HybridRecommender | None = None
        self._lock = RLock()
        self.load_error: str | None = None

    @property
    def ready(self) -> bool:
        return self._model is not None

    @property
    def model(self) -> HybridRecommender:
        if self._model is None:
            raise RuntimeError(self.load_error or "recommender artifact is not loaded")
        return self._model

    def load(self) -> None:
        with self._lock:
            try:
                artifact = RecommenderArtifact.load(self.artifact_path)
                self._model = HybridRecommender(artifact)
                self.load_error = None
            except Exception as error:
                self._model = None
                self.load_error = str(error)
                raise

    def recommend(
        self,
        user_id: int,
        limit: int,
        relevance_weight: float,
        preferred_genres: list[str] | None,
    ) -> list[Recommendation]:
        with self._lock:
            return self.model.recommend(
                user_id,
                limit=limit,
                relevance_weight=relevance_weight,
                preferred_genres=preferred_genres,
            )
