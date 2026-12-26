"""Print dense, BM25, fused, and reranked results for one query."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.services.rag_engine import HybridRAGEngine


def print_hits(title: str, hits: list[dict], score_key: str) -> None:
    print(f"\n--- {title} ---")
    for rank, hit in enumerate(hits, start=1):
        score = float(hit.get(score_key, 0.0))
        print(
            f"[{rank}] score={float(score):.4f} article={hit.get('article_number', 'unknown')} "
            f"page={hit.get('page', '?')} section={hit.get('document_section', 'unknown')}"
        )
        print(str(hit.get("content", "")).replace("\n", " ")[:500])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--fused-limit",
        type=int,
        default=20,
        help="Number of RRF candidates sent to the Cross-Encoder",
    )
    parser.add_argument("--article")
    parser.add_argument("--section", choices=("code", "issuing_law"))
    parser.add_argument(
        "--no-reranker",
        action="store_true",
        help="Skip the Cross-Encoder for a fast retrieval check",
    )
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--bm25-weight", type=float, default=1.0)
    parser.add_argument("--summary", action="store_true", help="Print article ranks only")
    args = parser.parse_args()
    engine = HybridRAGEngine(load_reranker=not args.no_reranker)
    if engine.reranker is not None:
        print(f"Cross-Encoder device: {engine.reranker.model.device}")
        print(f"Cross-Encoder max_length: {engine.rerank_max_length}")
        print(f"Cross-Encoder batch_size: {engine.rerank_batch_size}")
    result = engine.search(
        args.query,
        fused_limit=args.fused_limit,
        final_top_k=args.top_k,
        article_number=args.article,
        document_section=args.section,
        dense_weight=args.dense_weight,
        sparse_weight=args.bm25_weight,
    )
    if args.summary:
        for title, hits in (
            ("Dense", result["dense"]),
            ("BM25", result["sparse"]),
            ("RRF", result["fused"]),
            ("Final", result["final"]),
        ):
            articles = [str(hit.get("article_number", "unknown")) for hit in hits]
            print(f"{title}: {articles}")
    else:
        print_hits("Dense", result["dense"], "score_dense")
        print_hits("BM25", result["sparse"], "score_sparse")
        print_hits("RRF fused", result["fused"], "score_rrf")
        print_hits("Cross-Encoder reranked", result["final"], "score_cross")
    print(f"\nLatency (ms): {result['latency_ms']}")


if __name__ == "__main__":
    main()
