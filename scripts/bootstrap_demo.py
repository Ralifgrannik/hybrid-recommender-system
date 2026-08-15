"""Create the synthetic demo artifact only when no artifact exists."""

from __future__ import annotations

import os
from pathlib import Path

from training.train import train_and_export


def main() -> None:
    artifact_path = Path(os.getenv("ARTIFACT_PATH", "artifacts/recommender.joblib"))
    if artifact_path.exists():
        print(f"Using existing artifact: {artifact_path}")
        return
    _, metrics = train_and_export("data/sample", artifact_path, factors=12, iterations=6)
    print(f"Created demo artifact: {artifact_path}; metrics={metrics}")


if __name__ == "__main__":
    main()
