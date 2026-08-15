from __future__ import annotations

import json
import time
from typing import Any


class RecommendationCache:
    def __init__(self, redis_url: str | None, ttl_seconds: int = 300) -> None:
        self.redis_url = redis_url
        self.ttl_seconds = ttl_seconds
        self._redis: Any = None
        self._memory: dict[str, tuple[float, dict[str, Any]]] = {}

    @property
    def backend(self) -> str:
        return "redis" if self._redis is not None else "memory"

    async def connect(self) -> None:
        if not self.redis_url:
            return
        try:
            from redis.asyncio import from_url

            client = from_url(self.redis_url, decode_responses=True)
            await client.ping()
            self._redis = client
        except Exception:
            self._redis = None

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()

    async def get(self, key: str) -> dict[str, Any] | None:
        if self._redis is not None:
            value = await self._redis.get(key)
            return json.loads(value) if value else None
        cached = self._memory.get(key)
        if cached is None:
            return None
        expires_at, value = cached
        if expires_at <= time.monotonic():
            self._memory.pop(key, None)
            return None
        return value

    async def set(self, key: str, value: dict[str, Any]) -> None:
        if self._redis is not None:
            await self._redis.set(key, json.dumps(value), ex=self.ttl_seconds)
            return
        self._memory[key] = (time.monotonic() + self.ttl_seconds, value)

    async def invalidate_user(self, user_id: int) -> None:
        prefix = f"recommendations:{user_id}:"
        if self._redis is not None:
            keys = [key async for key in self._redis.scan_iter(match=f"{prefix}*")]
            if keys:
                await self._redis.delete(*keys)
            return
        for key in [key for key in self._memory if key.startswith(prefix)]:
            self._memory.pop(key, None)
