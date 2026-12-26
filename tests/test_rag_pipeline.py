"""Deterministic schema validation and RRF behavior tests."""

import pytest
from pydantic import ValidationError

from app.schemas import ChunkCitation, QueryRequest
from app.services.rag_engine import HybridRAGEngine


def test_query_request_accepts_valid_prompt_and_default_top_k() -> None:
    request = QueryRequest(prompt="ما هي أنواع المساهمات في الشركة؟")
    assert request.prompt == "ما هي أنواع المساهمات في الشركة؟"
    assert request.top_k == 5
    assert request.session_id is not None


@pytest.mark.parametrize("prompt", ["", "   "])
def test_query_request_rejects_empty_or_whitespace_prompt(prompt: str) -> None:
    with pytest.raises(ValidationError):
        QueryRequest(prompt=prompt)


@pytest.mark.parametrize("top_k", [0, 21, -1])
def test_query_request_rejects_top_k_outside_bounds(top_k: int) -> None:
    with pytest.raises(ValidationError):
        QueryRequest(prompt="Valid legal question", top_k=top_k)


@pytest.mark.parametrize("top_k", [1, 20])
def test_query_request_accepts_top_k_bounds(top_k: int) -> None:
    assert QueryRequest(prompt="Valid legal question", top_k=top_k).top_k == top_k


def test_chunk_citation_is_immutable() -> None:
    citation = ChunkCitation(
        chunk_id="chunk-5",
        article_number="5",
        page=3,
        section="code",
        score=0.94,
        content_snippet="Excerpt",
    )
    with pytest.raises(ValidationError):
        citation.score = 0.5  # type: ignore[misc]


def test_rrf_prefers_documents_high_in_both_rankings() -> None:
    dense = [{"chunk_id": "a"}, {"chunk_id": "b"}, {"chunk_id": "c"}]
    sparse = [{"chunk_id": "a"}, {"chunk_id": "c"}, {"chunk_id": "d"}]

    fused, _ = HybridRAGEngine.reciprocal_rank_fusion(dense, sparse, k=60, top_n=4)

    assert [item["chunk_id"] for item in fused] == ["a", "c", "b", "d"]
    assert fused[0]["score_rrf"] == pytest.approx(2 / 61)
