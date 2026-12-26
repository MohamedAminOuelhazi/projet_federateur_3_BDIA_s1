"""Dense + BM25 retrieval, Reciprocal Rank Fusion, and Cross-Encoder reranking."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

LOG = logging.getLogger("tuncase.rag")
ROOT = Path(__file__).resolve().parents[2]


def tokenize_arabic(text: str) -> list[str]:
    """Normalize common Arabic letter variants and return Arabic/Latin terms."""
    text = re.sub(r"[\u064b-\u065f\u0670\u0640]", "", text)
    replacements: dict[str, str | int | None] = {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
    }
    text = text.translate(str.maketrans(replacements))
    return re.findall(r"[\u0621-\u064a]+|[a-zA-Z0-9]+", text.lower())


def stable_key(hit: dict[str, Any]) -> str:
    if hit.get("chunk_id") is not None:
        return str(hit["chunk_id"])
    content_hash = hashlib.sha256(str(hit.get("content", "")).encode("utf-8")).hexdigest()
    return f"{hit.get('doc_id')}:{hit.get('page')}:{hit.get('article_number')}:{content_hash}"


class HybridRAGEngine:
    """Search the indexed corpus with dense and sparse retrieval, then rerank."""

    def __init__(
        self,
        qdrant_host: str | None = None,
        qdrant_port: int | None = None,
        collection_name: str | None = None,
        embedding_model_name: str | None = None,
        reranker_model_name: str | None = None,
        load_reranker: bool = True,
    ) -> None:
        self.host = qdrant_host or os.getenv("QDRANT_HOST", "localhost")
        self.port = qdrant_port or int(os.getenv("QDRANT_REST_PORT", "6333"))
        self.collection = collection_name or os.getenv(
            "QDRANT_COLLECTION_NAME", "tuncase_cases_bge_m3"
        )
        self.embedding_model_name = embedding_model_name or os.getenv(
            "EMBEDDING_MODEL_NAME", "BAAI/bge-m3"
        )
        self.reranker_model_name = reranker_model_name or os.getenv(
            "RERANKER_MODEL_NAME", "BAAI/bge-reranker-v2-m3"
        )
        self.rerank_max_length = int(os.getenv("RERANKER_MAX_LENGTH", "384"))
        self.rerank_batch_size = int(os.getenv("RERANKER_BATCH_SIZE", "8"))
        self.client = QdrantClient(host=self.host, port=self.port, timeout=60)
        os.environ["USE_TF"] = "0"
        os.environ["HF_HOME"] = os.getenv("MODEL_CACHE_DIR", str(ROOT / ".cache" / "huggingface"))
        from sentence_transformers import CrossEncoder, SentenceTransformer

        device = os.getenv("BGE_DEVICE", "auto").strip()
        model_kwargs = {} if not device or device.lower() == "auto" else {"device": device}
        self.embedder = SentenceTransformer(self.embedding_model_name, **model_kwargs)
        self.reranker = (
            CrossEncoder(
                self.reranker_model_name, max_length=self.rerank_max_length, **model_kwargs
            )
            if load_reranker
            else None
        )
        if self.reranker is not None:
            LOG.info(
                "Cross-Encoder device=%s max_length=%s",
                self.reranker.model.device,
                self.rerank_max_length,
            )
        self._bm25: BM25Okapi | None = None
        self._bm25_docs: list[dict[str, Any]] = []
        self._load_bm25_corpus()

    @staticmethod
    def _payload_filter(
        article_number: str | None, document_section: str | None
    ) -> models.Filter | None:
        conditions = []
        if article_number:
            conditions.append(
                models.FieldCondition(
                    key="article_number", match=models.MatchValue(value=str(article_number))
                )
            )
        if document_section:
            conditions.append(
                models.FieldCondition(
                    key="document_section", match=models.MatchValue(value=document_section)
                )
            )
        return models.Filter(must=conditions) if conditions else None

    def _load_bm25_corpus(self) -> None:
        """Load stored chunks once so lexical search uses the same indexed corpus."""
        docs: list[dict[str, Any]] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                content = str(payload.get("content", "")).strip()
                # Drop page headings that were carried into a neighboring article segment.
                if (
                    payload.get("document_section") == "code"
                    and payload.get("article_number") == "unknown"
                ):
                    continue
                if content:
                    docs.append({**payload, "chunk_id": str(point.id), "content": content})
            if offset is None:
                break
        if not docs:
            raise ValueError(
                f"Collection {self.collection!r} is empty; run scripts/ingest.py first."
            )
        self._bm25_docs = docs
        self._bm25 = BM25Okapi([tokenize_arabic(doc["content"]) for doc in docs])
        LOG.info("Loaded %s chunks into the in-memory Arabic BM25 index", len(docs))

    def dense_search(
        self,
        query: str,
        limit: int = 20,
        article_number: str | None = None,
        document_section: str | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        started = time.perf_counter()
        query_vector = self.embedder.encode(
            query, normalize_embeddings=True, convert_to_numpy=True
        ).tolist()
        response = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            query_filter=self._payload_filter(article_number, document_section),
            limit=limit,
            with_payload=True,
        )
        hits = []
        for point in response.points:
            payload = point.payload or {}
            hits.append({**payload, "chunk_id": str(point.id), "score_dense": float(point.score)})
        return hits, (time.perf_counter() - started) * 1000

    def sparse_search(
        self,
        query: str,
        limit: int = 20,
        article_number: str | None = None,
        document_section: str | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        if self._bm25 is None:
            raise RuntimeError("BM25 corpus is not initialized.")
        started = time.perf_counter()
        scores = self._bm25.get_scores(tokenize_arabic(query))
        candidates = []
        for index, score in enumerate(scores):
            doc = self._bm25_docs[index]
            if article_number and str(doc.get("article_number")) != str(article_number):
                continue
            if document_section and doc.get("document_section") != document_section:
                continue
            if score > 0:
                candidates.append((float(score), index))
        candidates.sort(key=lambda item: item[0], reverse=True)
        hits = []
        for score, index in candidates[:limit]:
            hits.append({**self._bm25_docs[index], "score_sparse": score})
        return hits, (time.perf_counter() - started) * 1000

    @staticmethod
    def reciprocal_rank_fusion(
        dense_hits: list[dict[str, Any]],
        sparse_hits: list[dict[str, Any]],
        k: int = 60,
        top_n: int = 20,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> tuple[list[dict[str, Any]], float]:
        started = time.perf_counter()
        if k < 1 or top_n < 1 or dense_weight <= 0 or sparse_weight <= 0:
            raise ValueError("RRF k, top_n, and source weights must be positive.")
        fused: dict[str, dict[str, Any]] = {}
        for hits, source, weight in (
            (dense_hits, "dense", dense_weight),
            (sparse_hits, "sparse", sparse_weight),
        ):
            for rank, hit in enumerate(hits, start=1):
                key = stable_key(hit)
                entry = fused.setdefault(key, {**hit, "score_rrf": 0.0, "retrieval_sources": []})
                entry["score_rrf"] += weight / (k + rank)
                entry["retrieval_sources"].append(source)
        ranked = sorted(fused.values(), key=lambda hit: hit["score_rrf"], reverse=True)[:top_n]
        return ranked, (time.perf_counter() - started) * 1000

    def rerank(
        self, query: str, candidates: list[dict[str, Any]], top_k: int = 5
    ) -> tuple[list[dict[str, Any]], float]:
        started = time.perf_counter()
        if not candidates:
            return [], (time.perf_counter() - started) * 1000
        if self.reranker is None:
            return candidates[:top_k], (time.perf_counter() - started) * 1000
        pairs = [[query, str(hit.get("content", ""))] for hit in candidates]
        scores = self.reranker.predict(
            pairs,
            batch_size=self.rerank_batch_size,
            show_progress_bar=False,
        )
        ranked = [
            {**hit, "score_cross": float(score)}
            for hit, score in zip(candidates, scores, strict=True)
        ]
        ranked.sort(key=lambda hit: hit["score_cross"], reverse=True)
        return ranked[:top_k], (time.perf_counter() - started) * 1000

    def search(
        self,
        query: str,
        dense_limit: int = 20,
        sparse_limit: int = 20,
        fused_limit: int = 20,
        final_top_k: int = 5,
        article_number: str | None = None,
        document_section: str | None = None,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> dict[str, Any]:
        """Run dense and BM25 retrieval concurrently, RRF, then reranking."""
        with ThreadPoolExecutor(max_workers=2) as executor:
            dense_future = executor.submit(
                self.dense_search, query, dense_limit, article_number, document_section
            )
            sparse_future = executor.submit(
                self.sparse_search, query, sparse_limit, article_number, document_section
            )
            dense_hits, dense_ms = dense_future.result()
            sparse_hits, sparse_ms = sparse_future.result()
        fused, rrf_ms = self.reciprocal_rank_fusion(
            dense_hits,
            sparse_hits,
            k=60,
            top_n=fused_limit,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )
        final, rerank_ms = self.rerank(query, fused, top_k=final_top_k)
        return {
            "query": query,
            "dense": dense_hits,
            "sparse": sparse_hits,
            "fused": fused,
            "final": final,
            "latency_ms": {
                "dense_total": round(dense_ms, 2),
                "sparse": round(sparse_ms, 2),
                "rrf": round(rrf_ms, 2),
                "rerank": round(rerank_ms, 2),
            },
        }
