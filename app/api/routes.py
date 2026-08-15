from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from starlette.concurrency import run_in_threadpool

from app.api.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    ModelInfo,
    RecommendationItem,
    RecommendationResponse,
)
from app.services.events import FeedbackEvent

router = APIRouter()


@router.get("/health", tags=["operations"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready", tags=["operations"])
def ready(request: Request) -> dict[str, str]:
    runtime = request.app.state.runtime
    if not runtime.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=runtime.load_error or "model is not loaded",
        )
    return {"status": "ready", "model_version": runtime.model.model_version}


@router.get(
    "/v1/recommendations/{user_id}",
    response_model=RecommendationResponse,
    tags=["recommendations"],
)
async def recommendations(
    request: Request,
    user_id: int,
    limit: Annotated[int | None, Query(ge=1)] = None,
    diversity: Annotated[float, Query(ge=0.0, le=1.0)] = 0.15,
    genres: Annotated[list[str] | None, Query()] = None,
) -> RecommendationResponse:
    runtime = request.app.state.runtime
    settings = request.app.state.settings
    cache = request.app.state.cache
    metrics = request.app.state.metrics
    if not runtime.ready:
        raise HTTPException(status_code=503, detail=runtime.load_error or "model is not loaded")
    requested_limit = min(limit or settings.default_limit, settings.max_limit)
    genre_key = ",".join(sorted(genres or []))
    cache_key = (
        f"recommendations:{user_id}:{requested_limit}:{diversity:.3f}:{genre_key}:"
        f"{runtime.model.model_version}"
    )
    started = time.perf_counter()
    cached = await cache.get(cache_key)
    if cached is not None:
        metrics.cache_events.labels(result="hit").inc()
        metrics.recommendation_latency.labels(cache="hit").observe(time.perf_counter() - started)
        cached["cache"] = "hit"
        return RecommendationResponse.model_validate(cached)

    metrics.cache_events.labels(result="miss").inc()
    result = await run_in_threadpool(
        runtime.recommend,
        user_id,
        requested_limit,
        1.0 - diversity,
        genres,
    )
    payload = RecommendationResponse(
        user_id=user_id,
        model_version=runtime.model.model_version,
        retrieval_backend=runtime.model.retrieval_backend,
        cache="miss",
        cold_start=user_id not in runtime.model.user_to_index,
        generated_at=datetime.now(UTC),
        recommendations=[
            RecommendationItem.model_validate(item, from_attributes=True) for item in result
        ],
    )
    await cache.set(cache_key, payload.model_dump(mode="json"))
    metrics.recommendation_latency.labels(cache="miss").observe(time.perf_counter() - started)
    return payload


@router.post(
    "/v1/events",
    response_model=FeedbackResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["feedback"],
)
async def record_event(request: Request, payload: FeedbackRequest) -> FeedbackResponse:
    runtime = request.app.state.runtime
    if not runtime.ready:
        raise HTTPException(status_code=503, detail="model is not loaded")
    event = FeedbackEvent.create(
        payload.user_id,
        payload.item_id,
        payload.event_type,
        payload.value,
        runtime.model.model_version,
    )
    await run_in_threadpool(request.app.state.event_store.record, event)
    await request.app.state.cache.invalidate_user(payload.user_id)
    request.app.state.metrics.feedback_events.labels(event_type=payload.event_type).inc()
    return FeedbackResponse(event_id=event.event_id)


@router.get("/v1/models/current", response_model=ModelInfo, tags=["operations"])
def model_info(request: Request) -> ModelInfo:
    runtime = request.app.state.runtime
    if not runtime.ready:
        raise HTTPException(status_code=503, detail=runtime.load_error or "model is not loaded")
    artifact = runtime.model.artifact
    return ModelInfo(
        version=artifact.version,
        ready=True,
        retrieval_backend=runtime.model.retrieval_backend,
        users=int(artifact.metadata["users"]),
        items=int(artifact.metadata["items"]),
        interactions=int(artifact.metadata["interactions"]),
        algorithm=str(artifact.metadata["algorithm"]),
    )


@router.get("/metrics", include_in_schema=False)
def prometheus_metrics(request: Request) -> Response:
    return Response(request.app.state.metrics.render(), media_type="text/plain; version=0.0.4")
