"""FastAPI route and SSE protocol tests using in-memory mocks."""

import json

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_endpoint(async_client: AsyncClient) -> None:
    response = await async_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "services": {"postgresql": True, "qdrant": True, "llm": True},
    }


@pytest.mark.asyncio
async def test_sync_chat_returns_answer_and_citations(async_client: AsyncClient) -> None:
    response = await async_client.post(
        "/api/v1/chat/sync",
        json={"prompt": "ما هي أنواع المساهمات؟", "top_k": 2},
    )

    assert response.status_code == 200
    payload = response.json()
    assert "ولا تدخل المساهمة بالعمل" in payload["answer"]
    assert [citation["article_number"] for citation in payload["citations"]] == ["5", "6"]
    assert payload["latency_ms"] > 0


@pytest.mark.asyncio
async def test_invalid_chat_payload_returns_422(async_client: AsyncClient) -> None:
    response = await async_client.post(
        "/api/v1/chat/sync",
        json={"prompt": " ", "top_k": 50},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_chat_stream_emits_complete_sse_lifecycle(async_client: AsyncClient) -> None:
    async with async_client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"prompt": "ما هي أنواع المساهمات؟", "top_k": 2},
    ) as response:
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        event_types = []
        async for line in response.aiter_lines():
            if line.startswith("data:"):
                packet = json.loads(line.removeprefix("data:").strip())
                event_types.append(packet["type"])

    assert event_types[0] == "status"
    assert "sources" in event_types
    assert event_types.count("token") == 2
    assert event_types[-1] == "done"
