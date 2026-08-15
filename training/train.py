"""Train, evaluate and export the production recommender artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from recommender.als import ImplicitALS
from recommender.artifacts import RecommenderArtifact
from recommender.evaluation import evaluate_leave_one_out
from recommender.hybrid import HybridRecommender
from training.data import leave_one_out_split, load_movielens, positive_interactions


def build_artifact(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    *,
    factors: int = 24,
    iterations: int = 8,
    regularization: float = 0.08,
    alpha: float = 20.0,
    version: str | None = None,
) -> RecommenderArtifact:
    catalogue = movies[["movieId", "title", "genres"]].drop_duplicates("movieId").copy()
    catalogue = catalogue.sort_values("movieId").reset_index(drop=True)
    known_items = set(map(int, catalogue["movieId"]))
    interactions = ratings.loc[ratings["movieId"].isin(known_items)].copy()
    if interactions.empty:
        raise ValueError("ratings and catalogue have no overlapping items")

    user_ids = np.array(sorted(interactions["userId"].unique()), dtype=np.int64)
    item_ids = catalogue["movieId"].to_numpy(dtype=np.int64)
    user_to_index = {int(user_id): index for index, user_id in enumerate(user_ids)}
    item_to_index = {int(item_id): index for index, item_id in enumerate(item_ids)}
    row_indices = interactions["userId"].map(user_to_index).to_numpy()
    column_indices = interactions["movieId"].map(item_to_index).to_numpy()
    strengths = np.maximum(interactions["rating"].to_numpy(dtype=np.float64) / 5.0, 0.01)
    matrix = sparse.csr_matrix(
        (strengths, (row_indices, column_indices)), shape=(len(user_ids), len(item_ids))
    )

    als = ImplicitALS(
        factors=min(factors, max(2, min(matrix.shape))),
        iterations=iterations,
        regularization=regularization,
        alpha=alpha,
    ).fit(matrix)

    text_features = (
        catalogue["genres"].fillna("").str.replace("|", " ", regex=False)
        + " "
        + catalogue["title"].fillna("")
    )
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        token_pattern=r"(?u)\b[\w-]+\b",
    )
    content_matrix = vectorizer.fit_transform(text_features).tocsr().astype(np.float32)

    counts = np.bincount(column_indices, minlength=len(item_ids)).astype(np.float32)
    popularity = np.log1p(counts)
    if popularity.max() > 0:
        popularity /= popularity.max()
    seen_by_user = {
        int(user_id): sorted({item_to_index[int(item_id)] for item_id in group["movieId"].tolist()})
        for user_id, group in interactions.groupby("userId")
    }
    generated_version = version or datetime.now(UTC).strftime("hybrid-%Y%m%d-%H%M%S")
    metadata = {
        "algorithm": "confidence-weighted-als+tfidf+popularity+mmr",
        "users": len(user_ids),
        "items": len(item_ids),
        "interactions": int(matrix.nnz),
        "factors": als.user_factors_.shape[1],
        "iterations": iterations,
        "regularization": regularization,
        "alpha": alpha,
        "feature_count": content_matrix.shape[1],
        "created_at": datetime.now(UTC).isoformat(),
    }
    return RecommenderArtifact(
        version=generated_version,
        item_ids=item_ids,
        user_ids=user_ids,
        titles=catalogue["title"].astype(str).tolist(),
        genres=catalogue["genres"].astype(str).tolist(),
        user_factors=als.user_factors_,
        item_factors=als.item_factors_,
        popularity=popularity,
        content_matrix=content_matrix,
        seen_by_user=seen_by_user,
        metadata=metadata,
    )


def train_and_export(
    data_dir: str | Path,
    artifact_path: str | Path,
    *,
    threshold: float = 3.5,
    factors: int = 24,
    iterations: int = 8,
    limit: int = 10,
) -> tuple[RecommenderArtifact, dict[str, float]]:
    raw_ratings, movies = load_movielens(data_dir)
    ratings = positive_interactions(raw_ratings, threshold)
    train_ratings, test_ratings = leave_one_out_split(ratings)

    evaluation_artifact = build_artifact(
        train_ratings, movies, factors=factors, iterations=iterations, version="evaluation"
    )
    metrics = evaluate_leave_one_out(
        HybridRecommender(evaluation_artifact), test_ratings, limit=limit
    )
    final_artifact = build_artifact(ratings, movies, factors=factors, iterations=iterations)
    target = final_artifact.save(artifact_path)
    checksum = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix(f"{target.suffix}.sha256").write_text(
        f"{checksum}  {target.name}\n", encoding="utf-8"
    )
    metrics_path = target.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    _log_mlflow(final_artifact, metrics, target)
    return final_artifact, metrics


def _log_mlflow(
    artifact: RecommenderArtifact, metrics: dict[str, float], artifact_path: Path
) -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        return
    try:
        import mlflow
    except ImportError as error:
        raise RuntimeError("Install the 'ops' extra to enable MLflow logging") from error
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT", "hybrid-recommender"))
    with mlflow.start_run(run_name=artifact.version):
        mlflow.log_params(
            {
                key: value
                for key, value in artifact.metadata.items()
                if isinstance(value, str | int | float | bool)
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(artifact_path), artifact_path="model")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/sample")
    parser.add_argument("--artifact-path", default="artifacts/recommender.joblib")
    parser.add_argument("--threshold", type=float, default=3.5)
    parser.add_argument("--factors", type=int, default=24)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--limit", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact, metrics = train_and_export(
        args.data_dir,
        args.artifact_path,
        threshold=args.threshold,
        factors=args.factors,
        iterations=args.iterations,
        limit=args.limit,
    )
    print(json.dumps({"version": artifact.version, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
