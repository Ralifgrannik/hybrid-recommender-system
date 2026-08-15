from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class FeedbackEvent:
    event_id: str
    user_id: int
    item_id: int
    event_type: str
    value: float | None
    model_version: str
    occurred_at: datetime

    @classmethod
    def create(
        cls,
        user_id: int,
        item_id: int,
        event_type: str,
        value: float | None,
        model_version: str,
    ) -> FeedbackEvent:
        return cls(
            event_id=str(uuid4()),
            user_id=user_id,
            item_id=item_id,
            event_type=event_type,
            value=value,
            model_version=model_version,
            occurred_at=datetime.now(UTC),
        )


class EventStore(Protocol):
    def initialize(self) -> None: ...

    def record(self, event: FeedbackEvent) -> None: ...


class MemoryEventStore:
    def __init__(self) -> None:
        self.events: list[FeedbackEvent] = []

    def initialize(self) -> None:
        return None

    def record(self, event: FeedbackEvent) -> None:
        self.events.append(event)


class DatabaseEventStore:
    def __init__(self, database_url: str) -> None:
        try:
            from sqlalchemy import (
                Column,
                DateTime,
                Float,
                Integer,
                MetaData,
                String,
                Table,
                create_engine,
            )
        except ImportError as error:
            raise RuntimeError("Install the 'ops' extra to use database event storage") from error
        self.engine = create_engine(database_url, pool_pre_ping=True)
        self.metadata = MetaData()
        self.table = Table(
            "recommendation_events",
            self.metadata,
            Column("event_id", String(36), primary_key=True),
            Column("user_id", Integer, nullable=False, index=True),
            Column("item_id", Integer, nullable=False, index=True),
            Column("event_type", String(32), nullable=False),
            Column("value", Float, nullable=True),
            Column("model_version", String(128), nullable=False),
            Column("occurred_at", DateTime(timezone=True), nullable=False),
        )

    def initialize(self) -> None:
        self.metadata.create_all(self.engine)

    def record(self, event: FeedbackEvent) -> None:
        from sqlalchemy import insert

        with self.engine.begin() as connection:
            connection.execute(
                insert(self.table).values(
                    event_id=event.event_id,
                    user_id=event.user_id,
                    item_id=event.item_id,
                    event_type=event.event_type,
                    value=event.value,
                    model_version=event.model_version,
                    occurred_at=event.occurred_at,
                )
            )


def create_event_store(database_url: str | None) -> EventStore:
    return DatabaseEventStore(database_url) if database_url else MemoryEventStore()
