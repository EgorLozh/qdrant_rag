#!/usr/bin/env python3
"""Агрегация метрик retrieval и OpenAI judge."""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from pathlib import Path

from scripts.io_utils import read_jsonl, write_json
from scripts.judge_responses import SCORE_DIMENSIONS
from scripts.retrieval_metrics import compute_retrieval_metrics
from scripts.systems import BENCHMARK_SYSTEMS


def _avg(vals: list[float]) -> float | None:
    return round(statistics.mean(vals), 2) if vals else None


def _collect_scores(rows: list[dict], system: str, dimension: str) -> list[float]:
    vals: list[float] = []
    for row in rows:
        scores = row.get("scores", {}).get(system, {})
        if dimension in scores:
            vals.append(float(scores[dimension]))
    return vals


def _systems_in_judge(rows: list[dict]) -> tuple[str, ...]:
    found: set[str] = set()
    for row in rows:
        found.update(row.get("scores", {}).keys())
    return tuple(s for s in BENCHMARK_SYSTEMS if s in found)


def _avg_scores_for_rows(rows: list[dict], systems: tuple[str, ...]) -> dict[str, dict[str, float | None]]:
    return {
        system: {dim: _avg(_collect_scores(rows, system, dim)) for dim in SCORE_DIMENSIONS}
        for system in systems
    }


def aggregate_judge(rows: list[dict]) -> dict:
    if not rows:
        return {}

    systems = _systems_in_judge(rows)
    by_category: dict[str, list[dict]] = defaultdict(list)
    unanswerable_rows: list[dict] = []

    for row in rows:
        by_category[row.get("category", "unknown")].append(row)
        if not row.get("answerable", True):
            unanswerable_rows.append(row)

    category_avgs = {
        cat: _avg_scores_for_rows(cat_rows, systems) for cat, cat_rows in by_category.items()
    }

    return {
        "total_judged": len(rows),
        "avg_scores": _avg_scores_for_rows(rows, systems),
        "by_category": category_avgs,
        "unanswerable": {
            "count": len(unanswerable_rows),
            "avg_refusal": {
                system: _avg(_collect_scores(unanswerable_rows, system, "refusal"))
                for system in systems
            },
        },
    }


def _systems_in_benchmark(rows: list[dict]) -> tuple[str, ...]:
    return tuple(s for s in BENCHMARK_SYSTEMS if any(s in r for r in rows))


def aggregate_latency(benchmark_rows: list[dict]) -> dict:
    systems = _systems_in_benchmark(benchmark_rows)

    def stats(vals: list[float]) -> dict | None:
        if not vals:
            return None
        sorted_v = sorted(vals)
        return {
            "p50": round(sorted_v[len(sorted_v) // 2], 1),
            "p95": round(sorted_v[int(len(sorted_v) * 0.95)], 1),
            "mean": round(statistics.mean(sorted_v), 1),
        }

    result: dict[str, dict | None] = {}
    for system in systems:
        vals = [
            r[system]["latency_ms"]
            for r in benchmark_rows
            if r.get(system, {}).get("latency_ms")
        ]
        result[system] = stats(vals)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Подсчёт метрик бенчмарка")
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--judge", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    benchmark_rows = read_jsonl(args.benchmark)
    judge_path = args.judge or args.benchmark.parent / "judge_results.jsonl"
    judge_rows = read_jsonl(judge_path) if judge_path.exists() else []

    bench_systems = _systems_in_benchmark(benchmark_rows)
    metrics = {
        "retrieval": {
            system: compute_retrieval_metrics(benchmark_rows, system_key=system)
            for system in bench_systems
        },
        "judge": aggregate_judge(judge_rows),
        "latency_ms": aggregate_latency(benchmark_rows),
    }

    output = args.output or args.benchmark.parent / "metrics_summary.json"
    write_json(output, metrics)
    print(f"Metrics: {output}")
    judge = metrics.get("judge", {})
    if judge.get("avg_scores"):
        for system, scores in judge["avg_scores"].items():
            overall = scores.get("overall")
            if overall is not None:
                print(f"  {system} overall avg: {overall}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
