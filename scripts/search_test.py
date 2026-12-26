"""Run a dense Top-k search against the TunCase Qdrant collection."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from qdrant_client import QdrantClient, models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--query", required=True, help="Question in Arabic (or another tested language)"
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--article", help="Optional article number, for example 112")
    args = parser.parse_args()
    if not 1 <= args.top_k <= 50:
        parser.error("--top-k must be between 1 and 50")

    # Avoid optional TensorFlow/Keras imports and keep model files in this project cache.
    os.environ["USE_TF"] = "0"
    os.environ["HF_HOME"] = os.getenv(
        "MODEL_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".cache" / "huggingface")
    )
    from sentence_transformers import SentenceTransformer

    model_name = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
    device = os.getenv("BGE_DEVICE", "auto").strip()
    model_kwargs = {} if not device or device.lower() == "auto" else {"device": device}
    embedder = SentenceTransformer(model_name, **model_kwargs)
    vector = embedder.encode(args.query, normalize_embeddings=True, convert_to_numpy=True).tolist()

    client = QdrantClient(
        host=os.getenv("QDRANT_HOST", "localhost"),
        port=int(os.getenv("QDRANT_REST_PORT", "6333")),
        timeout=60,
    )
    collection = os.getenv("QDRANT_COLLECTION_NAME", "tuncase_cases_bge_m3")
    query_filter = None
    if args.article:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="article_number", match=models.MatchValue(value=args.article)
                )
            ]
        )

    response = client.query_points(
        collection_name=collection,
        query=vector,
        query_filter=query_filter,
        limit=args.top_k,
        with_payload=True,
    )
    if not response.points:
        print(
            "No matching chunks found. Check that ingestion completed and that the collection/filter is correct."
        )
        return
    for rank, point in enumerate(response.points, start=1):
        payload = point.payload or {}
        article = payload.get("article_number", "unknown")
        print(
            f"\n[{rank}] score={point.score:.4f} | article={article} | "
            f"page={payload.get('page', '?')} | source={payload.get('source', '?')}"
        )
        print(str(payload.get("content", "")).replace("\n", " ")[:700])


if __name__ == "__main__":
    main()
