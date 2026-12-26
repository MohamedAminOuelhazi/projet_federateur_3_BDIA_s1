"""Score previously generated samples using Ragas in the isolated environment."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from openai import AsyncOpenAI, OpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextRecall, Faithfulness


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/ragas_samples.json"))
    parser.add_argument("--output", type=Path, default=Path("data/ragas_scores.json"))
    args = parser.parse_args()
    model = os.getenv("LLM_JUDGE_MODEL", "granite4.1:3b")
    client = OpenAI(
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.getenv("LLM_API_KEY", "ollama"),
    )
    async_client = AsyncOpenAI(
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.getenv("LLM_API_KEY", "ollama"),
    )
    samples = json.loads(args.input.read_text(encoding="utf-8-sig"))
    judge = llm_factory(model, provider="openai", client=client)
    embeddings = OpenAIEmbeddings(
        client=async_client,
        model=os.getenv("LLM_EMBEDDING_MODEL", "nomic-embed-text"),
    )
    faithfulness = Faithfulness(llm=judge)
    answer_relevancy = AnswerRelevancy(llm=judge, embeddings=embeddings)
    context_recall = ContextRecall(llm=judge)

    async def score_sample(item: dict) -> dict:
        faith, relevance, recall = await asyncio.gather(
            faithfulness.ascore(
                user_input=item["user_input"],
                response=item["response"],
                retrieved_contexts=item["retrieved_contexts"],
            ),
            answer_relevancy.ascore(
                user_input=item["user_input"],
                response=item["response"],
            ),
            context_recall.ascore(
                user_input=item["user_input"],
                retrieved_contexts=item["retrieved_contexts"],
                reference=item["reference"],
            ),
        )
        return {
            "id": item.get("id"),
            "faithfulness": faith.value,
            "answer_relevancy": relevance.value,
            "context_recall": recall.value,
        }

    async def score_all() -> list[dict]:
        return await asyncio.gather(*(score_sample(item) for item in samples))

    results = asyncio.run(score_all())
    for result in results:
        print(result)
    averages = {
        key: sum(float(result[key]) for result in results) / len(results)
        for key in ("faithfulness", "answer_relevancy", "context_recall")
    }
    print("Mean scores:", averages)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"per_question": results, "mean": averages}, indent=2), encoding="utf-8"
    )
    print(f"Saved Ragas scores to {args.output}")


if __name__ == "__main__":
    main()
