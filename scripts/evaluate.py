"""Retrieval ablation and latency for all modes, then optional Ragas scores."""
import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

from ragengine.config import Settings
from ragengine.evaluation.metrics import first_relevant_rank, paired_bootstrap_ci
from ragengine.generation.answerer import Answerer
from ragengine.retrieval.pipeline import Mode, RetrievalPipeline

REPEATS = 5
PAUSE_SECONDS = 20   # free-tier tokens-per-minute limit


def evaluate_retrieval(pipeline, golden) -> tuple[dict, list[str]]:
    results, hit_lists = {}, {}
    for mode in Mode:
        ranks, latencies = [], []
        for item in golden:
            for repeat in range(REPEATS):
                result = pipeline.search(item["question"], mode)
                latencies.append(result.timings_ms["total"])
                if repeat == 0:
                    ranks.append(first_relevant_rank(
                        result.hits, item["source"], item["gold_pages"]
                    ))
        hit_lists[mode] = [float(r > 0) for r in ranks]
        results[mode.value] = {
            "ranks": ranks,
            "hit_rate": float(np.mean(hit_lists[mode])),
            "mrr": float(np.mean([1 / r if r else 0 for r in ranks])),
            "p50_ms": float(np.percentile(latencies, 50)),
            "p95_ms": float(np.percentile(latencies, 95)),
        }

    low, high = paired_bootstrap_ci(
        hit_lists[Mode.DENSE], hit_lists[Mode.HYBRID]
    )
    results["hit_rate_gain_95ci"] = [low, high]
    lines = [
       (f"Questions: {len(golden)}. Latency: {REPEATS} runs per question, "
         "retrieval only."), "",
        "| Mode | Hit rate@k | MRR | p50 ms | p95 ms |", "|---|---|---|---|---|",
    ]
    for mode in Mode:
        r = results[mode.value]
        lines.append(
            f"| {mode.value} | {r['hit_rate']:.2f} | {r['mrr']:.2f} "
            f"| {r['p50_ms']:.0f} | {r['p95_ms']:.0f} |"
        )
       lines += ["", ("Hit rate gain, dense to hybrid, 95% CI: "
                   f"[{low:+.2f}, {high:+.2f}]")]
    return results, lines


async def evaluate_ragas(pipeline, golden, settings) -> tuple[dict, list[str]]:
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextRecall, Faithfulness

    judge = llm_factory(
        settings.judge_name,
        client=AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.require_key(),
            max_retries=5,
        ),
        max_tokens=4096,
    )
    recall, faithfulness = ContextRecall(llm=judge), Faithfulness(llm=judge)
    answerer = Answerer(settings)
    scores = {"recall_dense": [], "recall_hybrid": [], "faithfulness": []}
    errors = refusals = 0

    async def record(name, metric, **inputs):
        nonlocal errors
        try:
            value = float((await metric.ascore(**inputs)).value)
            if np.isnan(value):
                raise ValueError("judge returned NaN")
            scores[name].append(value)
            except Exception as error:  # noqa: BLE001 - count and continue
            errors += 1
            print(f"{name} failed: {error}")
        await asyncio.sleep(PAUSE_SECONDS)

    for number, item in enumerate(golden, start=1):
        question = item["question"]
        print(f"Ragas {number}/{len(golden)}: {question}")
        for mode in (Mode.DENSE, Mode.HYBRID):
            hits = pipeline.search(question, mode).hits
            contexts = [h.chunk.text for h in hits]
            await record(
                f"recall_{mode.value}", recall, user_input=question,
                retrieved_contexts=contexts, reference=item["reference"],
            )
        try:
            answer = answerer.answer(question, hits)
             except Exception as error:  # noqa: BLE001 - count and continue
            errors += 1
            print(f"answer failed: {error}")
            continue
        if answer.refused:
            refusals += 1
            continue
        await record(
            "faithfulness", faithfulness, user_input=question,
            response=answer.text, retrieved_contexts=contexts,
        )

    results = {
        name: {"mean": float(np.mean(v)) if v else None, "n": len(v)}
        for name, v in scores.items()
    }
    results.update(errors=errors, refusals=refusals)
    lines = ["", "| Ragas metric | Mean | n |", "|---|---|---|"]
    for name in scores:
        r = results[name]
        mean = "n/a" if r["mean"] is None else f"{r['mean']:.2f}"
        lines.append(f"| {name} | {mean} | {r['n']} |")
    lines += ["", f"Failed calls: {errors}. Refused answers: {refusals}."]
    return results, lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ragas", type=int, default=0, help="questions to judge")
    args = parser.parse_args()

    settings = Settings()
    golden = [
        json.loads(line)
        for line in Path("eval/golden.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    if not golden:
        raise SystemExit("eval/golden.jsonl is empty")

    def save(results, lines):
        config = settings.model_dump(exclude={"llm_api_key"})
        Path("eval/results.json").write_text(
            json.dumps({"config": config, **results}, indent=2), "utf-8"
        )
        Path("eval/results.md").write_text("\n".join(lines) + "\n", "utf-8")

    pipeline = RetrievalPipeline(settings)
    try:
        pipeline.search("warm up")
        retrieval, lines = evaluate_retrieval(pipeline, golden)
        results = {"retrieval": retrieval}
        save(results, lines)   # keep these even if Ragas fails
        print("\n".join(lines))
        if args.ragas:
            ragas, extra = asyncio.run(
                evaluate_ragas(pipeline, golden[:args.ragas], settings)
            )
            results["ragas"] = ragas
            save(results, lines + extra)
            print("\n".join(extra))
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
