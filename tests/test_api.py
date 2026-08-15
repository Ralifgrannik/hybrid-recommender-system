from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.events import MemoryEventStore


def test_recommendation_cache_and_feedback_invalidation(artifact_path: Path) -> None:
    event_store = MemoryEventStore()
    application = create_app(
        settings=Settings(artifact_path=artifact_path, bootstrap_demo=False),
        event_store=event_store,
    )

    with TestClient(application) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200

        first = client.get("/v1/recommendations/1?limit=5")
        assert first.status_code == 200
        assert first.json()["cache"] == "miss"
        assert len(first.json()["recommendations"]) == 5

        second = client.get("/v1/recommendations/1?limit=5")
        assert second.json()["cache"] == "hit"

        feedback = client.post(
            "/v1/events",
            json={"user_id": 1, "item_id": 13, "event_type": "click"},
        )
        assert feedback.status_code == 202
        assert len(event_store.events) == 1

        after_feedback = client.get("/v1/recommendations/1?limit=5")
        assert after_feedback.json()["cache"] == "miss"


def test_cold_start_model_info_and_metrics(artifact_path: Path) -> None:
    application = create_app(settings=Settings(artifact_path=artifact_path))

    with TestClient(application) as client:
        response = client.get("/v1/recommendations/999?limit=3&genres=Sci-Fi")
        assert response.status_code == 200
        assert response.json()["cold_start"] is True

        model = client.get("/v1/models/current")
        assert model.status_code == 200
        assert model.json()["version"] == "test-model"

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "recommender_http_requests_total" in metrics.text
