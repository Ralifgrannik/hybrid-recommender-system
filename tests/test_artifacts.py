from pathlib import Path

from recommender.artifacts import RecommenderArtifact


def test_artifact_round_trip(artifact_path: Path) -> None:
    loaded = RecommenderArtifact.load(artifact_path)

    assert loaded.version == "test-model"
    assert loaded.metadata["algorithm"].startswith("confidence-weighted-als")
    assert len(loaded.item_ids) == 20
