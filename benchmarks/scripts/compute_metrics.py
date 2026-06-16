#!/usr/bin/env python3
"""Агрегация метрик retrieval и OpenAI judge."""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scripts.io_utils import read_jsonl, write_json
from scripts.retrieval_metrics import compute_retrieval_metrics


def aggregate_judge(rows: list[dict]) -> dict:
    if not rows:
        return {}

    winners = Counter(r.get("winner_system", "tie") for r in rows)
    total = len(rows)

    by_category: dict[str, Counter] = defaultdict(Counter)
    qdrant_faith: list[float] = []
    owui_faith: list[float] = []
    qdrant_comp: list[float] = []
    owui_comp: list[float] = []
    refusal_qdrant = 0
    refusal_owui = 0
    unanswerable_n = 0

    for row in rows:
        cat = row.get("category", "unknown")
        by_category[cat][row.get("winner_system", "tie")] += 1

        if row.get("answer_qdrant_rag_faithfulness") is not None:
            qdrant_faith.append(float(row["answer_qdrant_rag_faithfulness"]))
        if row.get("answer_openwebui_faithfulness") is not None:
            owui_faith.append(float(row["answer_openwebui_faithfulness"]))
        if row.get("answer_qdrant_rag_completeness") is not None:
            qdrant_comp.append(float(row["answer_qdrant_rag_completeness"]))
        if row.get("answer_openwebui_completeness") is not None:
            owui_comp.append(float(row["answer_openwebui_completeness"]))

        if not row.get("answerable", True):
            unanswerable_n += 1
            winner = row.get("winner_system")
            q_ans = row.get("answer_qdrant_rag_faithfulness", 0)
            o_ans = row.get("answer_openwebui_faithfulness", 0)
            # lower faithfulness on unanswerable with fabricated answer is bad;
            # winner tie/both_wrong with refusal phrases handled by judge
            if winner == "qdrant_rag":
                refusal_qdrant += 1
            elif winner == "openwebui":
                refusal_owui += 1

    def avg(vals: list[float]) -> float | None:
        return round(statistics.mean(vals), 3) if vals else None

    return {
        "total_judged": total,
        "win_rate": {k: round(v / total, 3) for k, v in winners.items()},
        "win_counts": dict(winners),
        "by_category": {cat: dict(counts) for cat, counts in by_category.items()},
        "avg_faithfulness": {
            "qdrant_rag": avg(qdrant_faith),
            "openwebui": avg(owui_faith),
        },
        "avg_completeness": {
            "qdrant_rag": avg(qdrant_comp),
            "openwebui": avg(owui_comp),
        },
        "unanswerable": {
            "count": unanswerable_n,
            "refusal_wins_qdrant_rag": refusal_qdrant,
            "refusal_wins_openwebui": refusal_owui,
        },
    }


def aggregate_latency(benchmark_rows: list[dict]) -> dict:
    q_lat = [
        r["qdrant_rag"]["latency_ms"]
        for r in benchmark_rows
        if r.get("qdrant_rag", {}).get("latency_ms")
    ]
    o_lat = [
        r["openwebui"]["latency_ms"]
        for r in benchmark_rows
        if r.get("openwebui", {}).get("latency_ms")
    ]

    def stats(vals: list[float]) -> dict | None:
        if not vals:
            return None
        sorted_v = sorted(vals)
        return {
            "p50": round(sorted_v[len(sorted_v) // 2], 1),
            "p95": round(sorted_v[int(len(sorted_v) * 0.95)], 1),
            "mean": round(statistics.mean(sorted_v), 1),
        }

    return {"qdrant_rag": stats(q_lat), "openwebui": stats(o_lat)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Подсчёт метрик бенчмарка")
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--judge", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    benchmark_rows = read_jsonl(args.benchmark)
    judge_path = args.judge or args.benchmark.parent / "judge_results.jsonl"
    judge_rows = read_jsonl(judge_path) if judge_path.exists() else []

    metrics = {
        "retrieval": {
            "qdrant_rag": compute_retrieval_metrics(benchmark_rows, system_key="qdrant_rag"),
            "openwebui": compute_retrieval_metrics(benchmark_rows, system_key="openwebui"),
        },
        "judge": aggregate_judge(judge_rows),
        "latency_ms": aggregate_latency(benchmark_rows),
    }

    output = args.output or args.benchmark.parent / "metrics_summary.json"
    write_json(output, metrics)
    print(f"Metrics: {output}")
    if metrics["judge"]:
        print(f"Win rate: {metrics['judge'].get('win_rate')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
