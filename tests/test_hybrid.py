from recommender.artifacts import RecommenderArtifact
from recommender.hybrid import HybridRecommender


def test_known_user_does_not_receive_seen_items(artifact: RecommenderArtifact) -> None:
    model = HybridRecommender(artifact)
    result = model.recommend(1, limit=5)
    seen_item_ids = {int(artifact.item_ids[index]) for index in artifact.seen_by_user[1]}

    assert len(result) == 5
    assert {item.item_id for item in result}.isdisjoint(seen_item_ids)
    assert all(0.0 <= item.score <= 1.0 for item in result)


def test_unknown_user_gets_genre_aware_cold_start(artifact: RecommenderArtifact) -> None:
    model = HybridRecommender(artifact)
    result = model.recommend(999, limit=5, preferred_genres=["Sci-Fi"])

    assert len(result) == 5
    assert any("Sci-Fi" in item.genres for item in result)
    assert all(item.reason in {"content", "popular"} for item in result)


def test_retrieval_backend_is_declared(artifact: RecommenderArtifact) -> None:
    assert HybridRecommender(artifact).retrieval_backend in {"numpy", "faiss"}
