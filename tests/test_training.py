import json
from pathlib import Path

from training.train import train_and_export

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_training_pipeline_exports_artifact_metrics_and_checksum(tmp_path: Path) -> None:
    target = tmp_path / "recommender.joblib"

    artifact, metrics = train_and_export(
        PROJECT_ROOT / "data" / "sample",
        target,
        factors=6,
        iterations=2,
        limit=10,
    )

    assert target.exists()
    assert target.with_suffix(".metrics.json").exists()
    assert target.with_suffix(".joblib.sha256").exists()
    assert artifact.metadata["interactions"] == 80
    assert metrics["evaluated_users"] == 10.0
    saved_metrics = json.loads(target.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    assert saved_metrics == metrics
