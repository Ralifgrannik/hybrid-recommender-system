from __future__ import annotations

from pathlib import Path

import pytest

from recommender.artifacts import RecommenderArtifact
from training.data import load_movielens, positive_interactions
from training.train import build_artifact

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def artifact() -> RecommenderArtifact:
    ratings, movies = load_movielens(PROJECT_ROOT / "data" / "sample")
    return build_artifact(
        positive_interactions(ratings),
        movies,
        factors=6,
        iterations=3,
        version="test-model",
    )


@pytest.fixture
def artifact_path(tmp_path: Path, artifact: RecommenderArtifact) -> Path:
    return artifact.save(tmp_path / "recommender.joblib")
