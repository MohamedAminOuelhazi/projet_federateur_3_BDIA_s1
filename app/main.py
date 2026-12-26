"""FastAPI RAG endpoint with SSE, local Ollama streaming, and async persistence."""

import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Query, Request
from sqlalchemy import func, select, text
from sse_starlette.sse import EventSourceResponse

from app.database import AsyncSessionLocal, Base, engine
from app.models import ChatMessage, ChatSession  # noqa: F401 - registers ORM metadata
from app.schemas import (
    ChatSyncResponse,
    ChunkCitation,
    HealthCheckResponse,
    HistoryItem,
    HistoryResponse,
    QueryRequest,
)
from app.services.llm_service import LocalLLM
from app.services.rag_engine import HybridRAGEngine

LOG = logging.getLogger("tuncase.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    app.state.rag_engine = await asyncio.to_thread(HybridRAGEngine, load_reranker=True)
    app.state.rag_lock = asyncio.Lock()
    app.state.llm = LocalLLM()
    app.state.dense_weight = float(os.getenv("RRF_DENSE_WEIGHT", "1"))
    app.state.bm25_weight = float(os.getenv("RRF_BM25_WEIGHT", "1"))
    app.state.fused_limit = int(os.getenv("RAG_FUSED_LIMIT", "20"))
    LOG.info(
        "TunCase API ready; LLM provider=%s model=%s", app.state.llm.provider, app.state.llm.model
    )
    try:
        yield
    finally:
        await engine.dispose()
        await app.state.llm.client.close()


app = FastAPI(
    title="TunCase RAG API",
    version="1.0.0",
    description="Hybrid Arabic legal retrieval with SSE token streaming.",
    lifespan=lifespan,
)


def sse_event(event_name: str, payload: dict[str, Any]) -> dict[str, str]:
    return {"event": event_name, "data": json.dumps(payload, ensure_ascii=False)}


def make_citations(hits: list[dict[str, Any]]) -> list[ChunkCitation]:
    citations: list[ChunkCitation] = []
    for hit in hits:
        score = hit.get("score_cross")
        if score is None:
            # With reranking disabled, expose the dense similarity when present.
            # BM25/RRF scores use different scales and should not be shown as a percent.
            score = hit.get("score_dense", 0.0)
        citations.append(
            ChunkCitation(
                chunk_id=str(hit.get("chunk_id", "")),
                article_number=(
                    str(hit["article_number"]) if hit.get("article_number") is not None else None
                ),
                page=(int(hit["page"]) if hit.get("page") is not None else None),
                section=hit.get("document_section"),
                score=float(score),
                content_snippet=str(hit.get("content", ""))[:500],
            )
        )
    return citations


async def persist_exchange(
    payload: QueryRequest,
    answer: str,
    citations: list[ChunkCitation],
    latency_ms: float,
) -> None:
    session_id = str(payload.session_id)
    async with AsyncSessionLocal() as db:
        chat_session = await db.get(ChatSession, session_id)
        if chat_session is None:
            db.add(ChatSession(id=session_id, title=payload.prompt[:255]))
            await db.flush()
        db.add_all(
            [
                ChatMessage(session_id=session_id, role="user", content=payload.prompt),
                ChatMessage(
                    session_id=session_id,
                    role="assistant",
                    content=answer,
                    latency_ms=latency_ms,
                    citations_data=[citation.model_dump() for citation in citations],
                ),
            ]
        )
        await db.commit()


async def event_generator(payload: QueryRequest, request: Request) -> AsyncIterator[dict[str, str]]:
    started = time.perf_counter()
    yield sse_event(
        "status",
        {"type": "status", "step": "retrieval", "message": "جارٍ البحث عن المقاطع القانونية…"},
    )

    filters = payload.filters
    article_number = filters.get("article_number")
    document_section = filters.get("document_section", filters.get("section"))
    try:
        retrieval_started = time.perf_counter()
        async with request.app.state.rag_lock:
            result = await asyncio.to_thread(
                request.app.state.rag_engine.search,
                payload.prompt,
                final_top_k=payload.top_k,
                fused_limit=request.app.state.fused_limit,
                article_number=str(article_number) if article_number is not None else None,
                document_section=str(document_section) if document_section is not None else None,
                dense_weight=request.app.state.dense_weight,
                sparse_weight=request.app.state.bm25_weight,
            )
        retrieval_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)
        hits = result["final"]
        citations = make_citations(hits)
        if await request.is_disconnected():
            return
        yield sse_event(
            "sources", {"type": "sources", "citations": [item.model_dump() for item in citations]}
        )
        contexts = [str(hit.get("content", "")) for hit in hits]

        answer_parts: list[str] = []
        generation_started = time.perf_counter()
        async for token in request.app.state.llm.stream_answer(payload.prompt, contexts):
            if await request.is_disconnected():
                return
            answer_parts.append(token)
            yield sse_event("token", {"type": "token", "content": token})

        generation_ms = round((time.perf_counter() - generation_started) * 1000, 2)
        total_latency_ms = round((time.perf_counter() - started) * 1000, 2)
        await persist_exchange(payload, "".join(answer_parts).strip(), citations, total_latency_ms)
        yield sse_event(
            "done",
            {
                "type": "done",
                "session_id": str(payload.session_id),
                "retrieval_ms": retrieval_ms,
                "generation_ms": generation_ms,
                "total_latency_ms": total_latency_ms,
            },
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        LOG.exception("RAG stream failed")
        yield sse_event(
            "error", {"type": "error", "message": "The RAG request could not be completed."}
        )


@app.get("/health", response_model=HealthCheckResponse, tags=["Observability"])
async def health_check() -> HealthCheckResponse:
    database_ok = False
    try:
        async with AsyncSessionLocal() as db:
            await db.execute(text("SELECT 1"))
        database_ok = True
    except Exception:
        LOG.exception("Database health check failed")
    return HealthCheckResponse(
        status="healthy" if database_ok else "degraded",
        services={
            "postgresql": database_ok,
            "qdrant": hasattr(app.state, "rag_engine"),
            "llm": hasattr(app.state, "llm"),
        },
    )


@app.post("/api/v1/chat/stream", tags=["RAG Serving"])
async def chat_stream(payload: QueryRequest, request: Request) -> EventSourceResponse:
    if not hasattr(request.app.state, "rag_engine"):
        raise HTTPException(status_code=503, detail="RAG engine is not ready")
    return EventSourceResponse(event_generator(payload, request), ping=15)


@app.post("/api/v1/chat/sync", response_model=ChatSyncResponse, tags=["RAG Serving"])
async def chat_sync(payload: QueryRequest, request: Request) -> ChatSyncResponse:
    """Return one complete RAG answer as JSON instead of an SSE stream."""
    if not hasattr(request.app.state, "rag_engine") or not hasattr(request.app.state, "llm"):
        raise HTTPException(status_code=503, detail="RAG engine is not ready")

    started = time.perf_counter()
    filters = payload.filters
    article_number = filters.get("article_number")
    document_section = filters.get("document_section", filters.get("section"))
    try:
        async with request.app.state.rag_lock:
            result = await asyncio.to_thread(
                request.app.state.rag_engine.search,
                payload.prompt,
                final_top_k=payload.top_k,
                fused_limit=request.app.state.fused_limit,
                article_number=str(article_number) if article_number is not None else None,
                document_section=str(document_section) if document_section is not None else None,
                dense_weight=request.app.state.dense_weight,
                sparse_weight=request.app.state.bm25_weight,
            )

        hits = result["final"]
        citations = make_citations(hits)
        contexts = [str(hit.get("content", "")) for hit in hits]
        answer_parts: list[str] = []
        async for token in request.app.state.llm.stream_answer(payload.prompt, contexts):
            answer_parts.append(token)

        answer = "".join(answer_parts).strip()
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        await persist_exchange(payload, answer, citations, latency_ms)
        return ChatSyncResponse(
            session_id=payload.session_id,
            answer=answer,
            citations=citations,
            latency_ms=latency_ms,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        LOG.exception("Synchronous RAG request failed")
        raise HTTPException(
            status_code=502, detail="The RAG request could not be completed."
        ) from exc


@app.get("/api/v1/history", response_model=HistoryResponse, tags=["RAG Serving"])
async def chat_history(
    limit: int = Query(default=10, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> HistoryResponse:
    """Return saved prompt/answer pairs, newest first, with latency and citations."""
    async with AsyncSessionLocal() as db:
        total = await db.scalar(
            select(func.count()).select_from(ChatMessage).where(ChatMessage.role == "user")
        )
        user_messages = list(
            (
                await db.scalars(
                    select(ChatMessage)
                    .where(ChatMessage.role == "user")
                    .order_by(ChatMessage.created_at.desc())
                    .limit(limit)
                    .offset(offset)
                )
            ).all()
        )

        assistant_by_exchange: dict[tuple[str, Any], ChatMessage] = {}
        if user_messages:
            session_ids = {message.session_id for message in user_messages}
            min_created_at = min(message.created_at for message in user_messages)
            max_created_at = max(message.created_at for message in user_messages)
            assistant_messages = list(
                (
                    await db.scalars(
                        select(ChatMessage).where(
                            ChatMessage.role == "assistant",
                            ChatMessage.session_id.in_(session_ids),
                            ChatMessage.created_at >= min_created_at,
                            ChatMessage.created_at <= max_created_at,
                        )
                    )
                ).all()
            )
            assistant_by_exchange = {
                (message.session_id, message.created_at): message for message in assistant_messages
            }

        items: list[HistoryItem] = []
        for user_message in user_messages:
            assistant_message = assistant_by_exchange.get(
                (user_message.session_id, user_message.created_at)
            )
            citation_data = assistant_message.citations_data if assistant_message else []
            items.append(
                HistoryItem(
                    session_id=user_message.session_id,
                    prompt=user_message.content,
                    answer=assistant_message.content if assistant_message else None,
                    latency_ms=assistant_message.latency_ms if assistant_message else None,
                    citations=[
                        ChunkCitation.model_validate(item) for item in (citation_data or [])
                    ],
                    created_at=user_message.created_at,
                )
            )

    return HistoryResponse(items=items, limit=limit, offset=offset, total=int(total or 0))
