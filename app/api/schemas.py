from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class RecommendationItem(BaseModel):
    item_id: int
    title: str
    genres: list[str]
    score: float = Field(ge=0.0, le=1.0)
    reason: Literal["collaborative", "content", "popular"]


class RecommendationResponse(BaseModel):
    user_id: int
    model_version: str
    retrieval_backend: Literal["numpy", "faiss"]
    cache: Literal["hit", "miss"]
    cold_start: bool
    generated_at: datetime
    recommendations: list[RecommendationItem]


class FeedbackRequest(BaseModel):
    user_id: int = Field(ge=1)
    item_id: int = Field(ge=1)
    event_type: Literal["view", "click", "like", "purchase", "rating"]
    value: float | None = None


class FeedbackResponse(BaseModel):
    event_id: str
    accepted: bool = True


class ModelInfo(BaseModel):
    version: str
    ready: bool
    retrieval_backend: str
    users: int
    items: int
    interactions: int
    algorithm: str
