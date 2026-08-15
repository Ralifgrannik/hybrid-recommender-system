import numpy as np

from recommender.reranking import mmr_rerank


def test_mmr_can_trade_relevance_for_genre_diversity() -> None:
    candidates = np.array([0, 1, 2])
    relevance = np.array([1.0, 0.99, 0.8])
    genres = ["Action|Sci-Fi", "Action|Sci-Fi", "Comedy|Romance"]

    result = mmr_rerank(candidates, relevance, genres, limit=2, relevance_weight=0.5)

    assert result == [0, 2]
