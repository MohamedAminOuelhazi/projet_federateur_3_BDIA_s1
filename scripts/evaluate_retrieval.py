"""Evaluate article-level retrieval against the TunCase reference dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.services.rag_engine import HybridRAGEngine


def article_rank(hits: list[dict], expected_article: str, expected_section: str) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if (
            str(hit.get("article_number", "")) == str(expected_article)
            and hit.get("document_section", "code") == expected_section
        ):
            return rank
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "benchmark_golden.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--no-reranker", action="store_true", help="Measure RRF only; do not load Cross-Encoder"
    )
    parser.add_argument(
        "--dense-weight", type=float, default=1.0, help="RRF weight for dense retrieval"
    )
    parser.add_argument(
        "--bm25-weight", type=float, default=1.0, help="RRF weight for BM25 retrieval"
    )
    parser.add_argument(
        "--query-overrides",
        type=Path,
        help="Optional JSON object mapping question IDs to alternate retrieval wording",
    )
    args = parser.parse_args()
    records = json.loads(args.dataset.read_text(encoding="utf-8-sig"))
    query_overrides = (
        json.loads(args.query_overrides.read_text(encoding="utf-8-sig"))
        if args.query_overrides
        else {}
    )
    if not isinstance(query_overrides, dict):
        raise ValueError("Query overrides must be a JSON object mapping IDs to query strings.")
    engine = HybridRAGEngine(load_reranker=not args.no_reranker)

    dense_hits_total = 0
    fused_hits_total = 0
    final_hits_total = 0
    dense_rr = 0.0
    fused_rr = 0.0
    final_rr = 0.0
    latencies: list[float] = []
    for item in records:
        query = query_overrides.get(item["id"], item["question"])
        result = engine.search(
            query,
            final_top_k=args.top_k,
            dense_weight=args.dense_weight,
            sparse_weight=args.bm25_weight,
        )
        expected_article = str(item["expected_article"])
        expected_section = item.get("expected_document_section", "code")
        dense_rank = article_rank(result["dense"], expected_article, expected_section)
        sparse_rank = article_rank(result["sparse"], expected_article, expected_section)
        fused_rank = article_rank(result["fused"], expected_article, expected_section)
        final_rank = article_rank(result["final"], expected_article, expected_section)
        dense_hits_total += dense_rank is not None and dense_rank <= args.top_k
        fused_hits_total += fused_rank is not None and fused_rank <= args.top_k
        final_hits_total += final_rank is not None and final_rank <= args.top_k
        dense_rr += 1 / dense_rank if dense_rank else 0.0
        fused_rr += 1 / fused_rank if fused_rank else 0.0
        final_rr += 1 / final_rank if final_rank else 0.0
        latency = sum(result["latency_ms"].values())
        latencies.append(latency)
        print(
            f"{item['id']}: article={expected_article} dense_rank={dense_rank} "
            f"bm25_rank={sparse_rank} rrf_rank={fused_rank} "
            f"reranked_rank={final_rank} retrieval_ms={latency:.2f}"
            f"{' query_override=yes' if item['id'] in query_overrides else ''}"
        )

    count = len(records)
    if not count:
        raise ValueError("Reference dataset is empty.")
    print(f"\nQuestions: {count}")
    if query_overrides:
        print(f"Questions using alternate retrieval wording: {len(query_overrides)}")
    print(f"RRF source weights: dense={args.dense_weight:g}, BM25={args.bm25_weight:g}")
    print(
        f"Dense Recall@{args.top_k}: {dense_hits_total / count:.3f} | MRR: {dense_rr / count:.3f}"
    )
    print(f"RRF Recall@{args.top_k}: {fused_hits_total / count:.3f} | MRR: {fused_rr / count:.3f}")
    print(
        f"Final Recall@{args.top_k}: {final_hits_total / count:.3f} | MRR: {final_rr / count:.3f}"
    )
    print(f"Mean retrieval pipeline latency (ms): {sum(latencies) / count:.2f}")
    print(
        "Faithfulness / Answer Relevance: not measured (no generated answers or judge configured)."
    )


if __name__ == "__main__":
    main()
