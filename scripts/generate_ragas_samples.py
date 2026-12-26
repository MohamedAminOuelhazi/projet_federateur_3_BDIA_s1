"""Use the project environment to retrieve contexts and generate answers."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.services.rag_engine import HybridRAGEngine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "benchmark_golden.json")
    parser.add_argument("--ids", nargs="+", default=["Q01", "Q02", "Q06"])
    parser.add_argument(
        "--query-overrides", type=Path, default=ROOT / "data" / "query_rewrite_experiment.json"
    )
    parser.add_argument("--no-reranker", action="store_true", help="Skip the slow Cross-Encoder")
    parser.add_argument(
        "--context-limit",
        type=int,
        default=5,
        help="Number of final retrieved passages to give the model",
    )
    parser.add_argument(
        "--dense-weight", type=float, default=1.0, help="RRF weight for dense retrieval"
    )
    parser.add_argument(
        "--bm25-weight", type=float, default=1.0, help="RRF weight for BM25 retrieval"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "ragas_samples.json")
    args = parser.parse_args()
    if args.context_limit < 1:
        raise SystemExit("--context-limit must be at least 1")

    client = OpenAI(
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.getenv("LLM_API_KEY", "ollama"),
    )
    model = os.getenv("LLM_MODEL", "granite4.1:3b")
    records = json.loads(args.dataset.read_text(encoding="utf-8-sig"))
    overrides = (
        json.loads(args.query_overrides.read_text(encoding="utf-8-sig"))
        if args.query_overrides
        else {}
    )
    selected = [item for item in records if item["id"] in set(args.ids)]
    if len(selected) != len(set(args.ids)):
        raise SystemExit("One or more requested IDs were not found in the benchmark.")

    engine = HybridRAGEngine(load_reranker=not args.no_reranker)
    generation_options: dict[str, object] = {}
    if model.startswith("qwen3.5:2b"):
        generation_options["extra_body"] = {"reasoning_effort": "none"}
    samples = []
    for item in selected:
        retrieval_query = overrides.get(item["id"], item["question"])
        result = engine.search(
            retrieval_query,
            final_top_k=args.context_limit,
            dense_weight=args.dense_weight,
            sparse_weight=args.bm25_weight,
        )
        contexts = [str(hit.get("content", "")) for hit in result["final"][: args.context_limit]]
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "أنت مساعد قانوني يجيب عن أسئلة مجلة الشركات التجارية. أجب بالعربية وباختصار. "
                        "استعمل فقط المقطع أو المقاطع التي تجيب مباشرة عن السؤال، وتجاهل المقاطع غير المرتبطة به. "
                        "لا تستنتج آجالا أو شروطا غير منصوص عليها حرفيا في المقاطع. حافظ بدقة على الأرقام والآجال "
                        "وأنواع المساهمات كما وردت. إذا لم تجد الجواب صراحة فقل: لا تكفي المقاطع المتاحة للإجابة. "
                        "اختم بذكر رقم الفصل الذي استندت إليه."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"السؤال:\n{item['question']}\n\nالمقاطع:\n" + "\n\n---\n\n".join(contexts)
                    ),
                },
            ],
            temperature=0,
            max_tokens=1200,
            stream=False,
            **generation_options,
        )
        answer = completion.choices[0].message.content or ""
        print(
            f"{item['id']}: generated {len(answer)} characters; retrieved {len(contexts)} contexts"
        )
        samples.append(
            {
                "id": item["id"],
                "user_input": item["question"],
                "response": answer,
                "reference": item["reference_answer"],
                "retrieved_contexts": contexts,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Ragas input samples to {args.output}")


if __name__ == "__main__":
    main()
