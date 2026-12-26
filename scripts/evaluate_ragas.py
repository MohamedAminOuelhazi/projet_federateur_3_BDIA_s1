"""Generate answers for a small benchmark sample and score them with Ragas."""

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
    args = parser.parse_args()

    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise SystemExit("NVIDIA_API_KEY is not set in this PowerShell session.")
    model = os.getenv("LLM_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")
    base_url = os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
    client = OpenAI(base_url=base_url, api_key=api_key)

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
    samples = []
    for item in selected:
        retrieval_query = overrides.get(item["id"], item["question"])
        result = engine.search(retrieval_query, final_top_k=5)
        contexts = [str(hit.get("content", "")) for hit in result["final"]]
        if not contexts:
            raise SystemExit(
                f"No context retrieved for {item['id']}; cannot generate a grounded answer."
            )
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "أجب بالعربية اعتمادا حصرا على المقاطع القانونية المقدمة. "
                        "لا تضف معلومات من خارجها. إذا لم تتضمن المقاطع الجواب فقل إن المعلومات غير كافية. "
                        "اذكر رقم الفصل عند توفره."
                    ),
                },
                {
                    "role": "user",
                    "content": "السؤال:\n"
                    + item["question"]
                    + "\n\nالمقاطع:\n"
                    + "\n\n---\n\n".join(contexts),
                },
            ],
            temperature=0,
            max_tokens=1200,
            stream=False,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        answer = response.choices[0].message.content or ""
        print(f"\n{item['id']} answer: {answer}")
        samples.append(
            {
                "user_input": item["question"],
                "response": answer,
                "reference": item["reference_answer"],
                "retrieved_contexts": contexts,
            }
        )

    from ragas import EvaluationDataset, evaluate
    from ragas.llms import llm_factory
    from ragas.metrics import AnswerRelevancy, Faithfulness, LLMContextRecall

    judge = llm_factory(model, provider="openai", client=client)
    metrics = [Faithfulness(llm=judge), AnswerRelevancy(llm=judge), LLMContextRecall(llm=judge)]
    evaluation = evaluate(EvaluationDataset.from_list(samples), metrics=metrics)
    print("\nRagas scores:")
    print(evaluation)


if __name__ == "__main__":
    main()
