from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.api.routes import router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.monitoring.metrics import Metrics
from app.services.cache import RecommendationCache
from app.services.events import EventStore, create_event_store
from app.services.runtime import RecommenderRuntime
from app.version import __version__

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    runtime: RecommenderRuntime | None = None,
    cache: RecommendationCache | None = None,
    event_store: EventStore | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    runtime = runtime or RecommenderRuntime(settings.artifact_path)
    cache = cache or RecommendationCache(settings.redis_url, settings.cache_ttl_seconds)
    event_store = event_store or create_event_store(settings.database_url)
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if settings.bootstrap_demo and not settings.artifact_path.exists():
            from training.train import train_and_export

            train_and_export("data/sample", settings.artifact_path, factors=12, iterations=6)
        try:
            runtime.load()
            metrics.model_ready.set(1)
        except Exception:
            metrics.model_ready.set(0)
            logger.exception("failed to load recommender artifact")
        await cache.connect()
        event_store.initialize()
        yield
        await cache.close()

    application = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Hybrid movie recommendation API with feedback collection and observability.",
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.runtime = runtime
    application.state.cache = cache
    application.state.event_store = event_store
    application.state.metrics = metrics

    @application.middleware("http")
    async def instrument_requests(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        path = request.scope.get("route").path if request.scope.get("route") else request.url.path
        metrics.requests.labels(
            method=request.method, path=path, status=str(response.status_code)
        ).inc()
        metrics.request_latency.labels(method=request.method, path=path).observe(
            time.perf_counter() - started
        )
        return response

    application.include_router(router)
    return application


app = create_app()
