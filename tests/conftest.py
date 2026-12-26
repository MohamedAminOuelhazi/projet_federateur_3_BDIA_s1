"""Fast, isolated fixtures for API and retrieval tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from app import main


@pytest.fixture
def mock_qdrant_client() -> MagicMock:
    """Return deterministic Qdrant points without opening a network connection."""
    points = [
        SimpleNamespace(
            id="mock-chunk-001",
            score=0.93,
            payload={
                "article_number": "5",
                "document_section": "code",
                "page": 3,
                "content": "تكون المساهمات في الشركة نقدا أو عينا أو عملا.",
            },
        ),
        SimpleNamespace(
            id="mock-chunk-002",
            score=0.82,
            payload={
                "article_number": "6",
                "document_section": "code",
                "page": 3,
                "content": "كل شريك مدين للشركة بمساهمته.",
            },
        ),
    ]
    client = MagicMock()
    client.query_points.return_value = SimpleNamespace(points=points)
    return client


@pytest.fixture
def mock_cross_encoder() -> MagicMock:
    """Return stable reranker scores without loading transformer weights."""
    cross_encoder = MagicMock()
    cross_encoder.predict.return_value = [0.94, 0.81]
    return cross_encoder


@pytest.fixture
def mock_rag_engine(mock_qdrant_client: MagicMock, mock_cross_encoder: MagicMock) -> Any:
    """Small synchronous stand-in matching HybridRAGEngine.search's API contract."""

    class FakeRagEngine:
        def search(
            self,
            query: str,
            final_top_k: int = 5,
            **_: Any,
        ) -> dict[str, Any]:
            points = mock_qdrant_client.query_points().points
            pairs = [[query, point.payload["content"]] for point in points]
            scores = mock_cross_encoder.predict(pairs)
            final = [
                {
                    **point.payload,
                    "chunk_id": point.id,
                    "score_dense": point.score,
                    "score_cross": score,
                }
                for point, score in zip(points, scores, strict=True)
            ]
            final.sort(key=lambda hit: hit["score_cross"], reverse=True)
            return {
                "final": final[:final_top_k],
                "latency_ms": {"dense_total": 1.0, "sparse": 0.5, "rrf": 0.1, "rerank": 0.2},
            }

    return FakeRagEngine()


@pytest.fixture
def mock_llm() -> Any:
    """Fake local model that yields two answer fragments, with no API request."""

    class FakeLLM:
        provider = "test"
        model = "fake-local-model"

        async def stream_answer(
            self, prompt: str, contexts: list[str]
        ) -> AsyncGenerator[str, None]:
            assert prompt
            assert contexts
            yield "تكون المساهمات نقدا أو عينا أو عملا، "
            yield "ولا تدخل المساهمة بالعمل في رأس المال (الفصل 5)."

    return FakeLLM()


@pytest.fixture
def mock_persist_exchange(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    persist = AsyncMock(return_value=None)
    monkeypatch.setattr(main, "persist_exchange", persist)
    return persist


@pytest.fixture
def mock_database(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDatabaseSession:
        execute = AsyncMock(return_value=None)

        async def __aenter__(self) -> FakeDatabaseSession:
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

    monkeypatch.setattr(main, "AsyncSessionLocal", FakeDatabaseSession)


@pytest.fixture
async def async_client(
    monkeypatch: pytest.MonkeyPatch,
    mock_rag_engine: Any,
    mock_llm: Any,
    mock_persist_exchange: AsyncMock,
    mock_database: None,
) -> AsyncGenerator[AsyncClient, None]:
    """Use ASGITransport so tests never start external services or model weights."""
    monkeypatch.setattr(main.app.state, "rag_engine", mock_rag_engine, raising=False)
    monkeypatch.setattr(main.app.state, "rag_lock", asyncio.Lock(), raising=False)
    monkeypatch.setattr(main.app.state, "llm", mock_llm, raising=False)
    monkeypatch.setattr(main.app.state, "dense_weight", 1.0, raising=False)
    monkeypatch.setattr(main.app.state, "bm25_weight", 1.0, raising=False)
    monkeypatch.setattr(main.app.state, "fused_limit", 20, raising=False)
    transport = ASGITransport(app=main.app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client
