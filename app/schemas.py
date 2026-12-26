"""Pydantic v2 DTOs for the TunCase streaming API."""

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


class QueryRequest(BaseModel):
    """Validated request body for RAG chat."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    prompt: str = Field(min_length=3, max_length=2000)
    session_id: UUID = Field(default_factory=uuid4)
    top_k: int = Field(default=5, ge=1, le=20)
    filters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("prompt")
    @classmethod
    def prompt_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must contain non-whitespace text")
        return value


class ChunkCitation(BaseModel):
    """A retrieved passage included in the SSE sources event."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    article_number: str | None = None
    page: int | None = None
    section: str | None = None
    score: float
    content_snippet: str = Field(max_length=500)


class StreamEventDTO(BaseModel):
    """JSON payload sent in one SSE event."""

    type: str
    data: dict[str, Any] = Field(default_factory=dict)


class ChatSyncResponse(BaseModel):
    """Non-streaming response for a completed RAG request."""

    session_id: UUID
    answer: str
    citations: list[ChunkCitation]
    latency_ms: float


class HistoryItem(BaseModel):
    """One persisted prompt/answer exchange and its metrics."""

    session_id: UUID
    prompt: str
    answer: str | None = None
    latency_ms: float | None = None
    citations: list[ChunkCitation] = Field(default_factory=list)
    created_at: datetime


class HistoryResponse(BaseModel):
    items: list[HistoryItem]
    limit: int
    offset: int
    total: int


class HealthCheckResponse(BaseModel):
    status: str
    services: dict[str, bool]
