"""Offline ranking metrics for leave-one-out evaluation."""

from __future__ import annotations

import math

import pandas as pd

from recommender.hybrid import HybridRecommender


def evaluate_leave_one_out(
    model: HybridRecommender, test_ratings: pd.DataFrame, limit: int = 10
) -> dict[str, float]:
    hits = 0
    ndcg = 0.0
    recommended_items: set[int] = set()
    evaluated = 0

    for row in test_ratings.itertuples(index=False):
        recommendations = model.recommend(int(row.userId), limit=limit, relevance_weight=1.0)
        ids = [recommendation.item_id for recommendation in recommendations]
        recommended_items.update(ids)
        evaluated += 1
        if int(row.movieId) in ids:
            rank = ids.index(int(row.movieId))
            hits += 1
            ndcg += 1.0 / math.log2(rank + 2)

    catalogue_size = len(model.artifact.item_ids)
    denominator = max(evaluated, 1)
    return {
        f"hit_rate@{limit}": hits / denominator,
        f"recall@{limit}": hits / denominator,
        f"ndcg@{limit}": ndcg / denominator,
        f"catalog_coverage@{limit}": len(recommended_items) / max(catalogue_size, 1),
        "evaluated_users": float(evaluated),
    }
