#!/usr/bin/env python3
"""Сводка judge: средние оценки по рубрике 1–10."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scripts.io_utils import read_jsonl
from scripts.judge_responses import SCORE_DIMENSIONS
from scripts.systems import BENCHMARK_SYSTEMS, SYSTEM_LABELS


def pct(count: int, total: int) -> str:
    if total == 0:
        return "—"
    return f"{count / total * 100:.1f}%"


DIM_LABELS = {
    "faithfulness": "Достоверность",
    "completeness": "Полнота",
    "relevance": "Релевантность",
    "refusal": "Корректность отказа",
    "overall": "Общая оценка",
}


def _systems_in_rows(rows: list[dict]) -> tuple[str, ...]:
    found: set[str] = set()
    for row in rows:
        found.update(row.get("scores", {}).keys())
    return tuple(s for s in BENCHMARK_SYSTEMS if s in found)


def _count_overall_below(rows: list[dict], system: str, threshold: int) -> tuple[int, int]:
    vals = [
        float(r["scores"][system]["overall"])
        for r in rows
        if r.get("scores", {}).get(system, {}).get("overall") is not None
    ]
    if not vals:
        return 0, 0
    below = sum(1 for v in vals if v < threshold)
    return below, len(vals)


def _count_overall_ge(rows: list[dict], system: str, threshold: int) -> tuple[int, int]:
    vals = [
        r["scores"][system]["overall"]
        for r in rows
        if r.get("scores", {}).get(system, {}).get("overall") is not None
    ]
    if not vals:
        return 0, 0
    good = sum(1 for v in vals if v >= threshold)
    return good, len(vals)


def print_score_table(
    rows: list[dict],
    system: str,
    *,
    overall_below: int | None = None,
) -> None:
    label = SYSTEM_LABELS.get(system, system)
    judged = [r for r in rows if r.get("scores", {}).get(system)]
    total = len(judged)
    if total == 0:
        return

    print(f"\n{label} — рубрика 1–10 (оценено вопросов: {total})\n")
    print(f"{'Критерий':<14}  {'Среднее':>8}  {'n':>6}")
    print(f"{'-' * 14}  {'-' * 8}  {'-' * 6}")

    for dim in SCORE_DIMENSIONS:
        vals = [
            float(r["scores"][system][dim])
            for r in judged
            if r.get("scores", {}).get(system, {}).get(dim) is not None
        ]
        if not vals:
            continue
        avg = sum(vals) / len(vals)
        print(f"{DIM_LABELS[dim]:<14}  {avg:>8.2f}  {len(vals):>6}")

    if overall_below is not None:
        below, n = _count_overall_below(judged, system, overall_below)
        if n:
            print(
                f"\n  общая оценка < {overall_below}: {below}/{n}  "
                f"({pct(below, n)})"
            )

    good, n = _count_overall_ge(rows, system, 7)
    if n:
        print(f"  общая оценка >= 7: {good}/{n}  ({pct(good, n)})")


def print_api_stats(benchmark_rows: list[dict]) -> None:
    total = len(benchmark_rows)
    if total == 0:
        return

    systems = tuple(s for s in BENCHMARK_SYSTEMS if benchmark_rows and s in benchmark_rows[0])
    for system in systems:
        label = SYSTEM_LABELS.get(system, system)
        ok = sum(1 for r in benchmark_rows if r.get(system, {}).get("status") == "ok")
        err = sum(1 for r in benchmark_rows if r.get(system, {}).get("status") == "error")
        skipped = sum(1 for r in benchmark_rows if r.get(system, {}).get("status") == "skipped")
        print(f"\n{label} — HTTP (всего вопросов: {total})")
        print(f"  ok:      {ok:>4}  ({pct(ok, total)})")
        print(f"  error:   {err:>4}  ({pct(err, total)})")
        if skipped:
            print(f"  skipped: {skipped:>4}  ({pct(skipped, total)})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Средние оценки judge по рубрике 1–10")
    parser.add_argument("--judge", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--benchmark", type=Path, default=None)
    parser.add_argument(
        "--all-systems",
        action="store_true",
        help="Показать таблицы для всех систем",
    )
    parser.add_argument(
        "--both-systems",
        action="store_true",
        help="(устар.) то же, что --all-systems",
    )
    parser.add_argument(
        "--overall-below",
        type=int,
        default=None,
        metavar="N",
        help="Показать число ответов с общей оценкой < N (например, --overall-below 5)",
    )
    args = parser.parse_args()

    if args.judge:
        judge_path = args.judge
    elif args.run_dir:
        judge_path = args.run_dir / "judge_results.jsonl"
    else:
        print("Укажите --judge или --run-dir", file=sys.stderr)
        return 1

    if not judge_path.exists():
        print(f"Нет файла: {judge_path}", file=sys.stderr)
        return 1

    rows = read_jsonl(judge_path)

    if rows and "scores" not in rows[0]:
        print(
            "Формат judge_results.jsonl устарел (pairwise). "
            "Перезапустите: python -m scripts.judge_responses --input ...",
            file=sys.stderr,
        )
        return 1

    systems = _systems_in_rows(rows)
    show_all = args.all_systems or args.both_systems

    if show_all:
        for system in systems:
            print_score_table(rows, system, overall_below=args.overall_below)
    elif systems:
        print_score_table(rows, systems[0], overall_below=args.overall_below)

    benchmark_path = args.benchmark
    if benchmark_path is None and args.run_dir:
        benchmark_path = args.run_dir / "benchmark_results.jsonl"
    if benchmark_path and benchmark_path.exists():
        print_api_stats(read_jsonl(benchmark_path))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
