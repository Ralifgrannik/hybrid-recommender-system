from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "recommender_http_requests_total",
            "HTTP requests processed by the recommendation API",
            ["method", "path", "status"],
            registry=self.registry,
        )
        self.request_latency = Histogram(
            "recommender_http_request_duration_seconds",
            "HTTP request latency",
            ["method", "path"],
            registry=self.registry,
        )
        self.recommendation_latency = Histogram(
            "recommender_generation_duration_seconds",
            "Recommendation generation latency",
            ["cache"],
            registry=self.registry,
        )
        self.cache_events = Counter(
            "recommender_cache_events_total",
            "Recommendation cache hits and misses",
            ["result"],
            registry=self.registry,
        )
        self.feedback_events = Counter(
            "recommender_feedback_events_total",
            "Recorded feedback events",
            ["event_type"],
            registry=self.registry,
        )
        self.model_ready = Gauge(
            "recommender_model_ready",
            "Whether a recommender artifact is loaded",
            registry=self.registry,
        )

    def render(self) -> bytes:
        return generate_latest(self.registry)
