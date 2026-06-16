#!/usr/bin/env python3
"""Сводка judge: голые числа и проценты для OpenWebUI vs qdrant_rag."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from scripts.io_utils import read_jsonl


def pct(count: int, total: int) -> str:
    if total == 0:
        return "—"
    return f"{count / total * 100:.1f}%"


def print_openwebui_table(win_counts: Counter[str], total: int) -> None:
    wins = win_counts.get("openwebui", 0)
    ties = win_counts.get("tie", 0)
    losses = win_counts.get("qdrant_rag", 0)
    both_wrong = win_counts.get("both_wrong", 0)

    rows = [
        ("Явно лучше qdrant_rag (победа judge)", wins),
        ("Ничья — ответ такой же хороший, как у qdrant", ties),
        ("Не хуже (победа + ничья)", wins + ties),
        ("Хуже qdrant_rag (проиграл)", losses),
        ("Оба ошиблись (both_wrong)", both_wrong),
    ]

    label_w = max(len(r[0]) for r in rows)
    print(f"\nOpenWebUI — judge (всего оценено: {total})\n")
    print(f"{'Как считать':<{label_w}}  {'Число':>6}  {'Из':>6}  {'%':>7}")
    print(f"{'-' * label_w}  {'-' * 6}  {'-' * 6}  {'-' * 7}")
    for label, count in rows:
        print(f"{label:<{label_w}}  {count:>6}  {total:>6}  {pct(count, total):>7}")


def print_qdrant_table(win_counts: Counter[str], total: int) -> None:
    wins = win_counts.get("qdrant_rag", 0)
    ties = win_counts.get("tie", 0)
    losses = win_counts.get("openwebui", 0)
    both_wrong = win_counts.get("both_wrong", 0)

    rows = [
        ("Явно лучше OpenWebUI (победа judge)", wins),
        ("Ничья", ties),
        ("Не хуже (победа + ничья)", wins + ties),
        ("Хуже OpenWebUI (проиграл)", losses),
        ("Оба ошиблись (both_wrong)", both_wrong),
    ]

    label_w = max(len(r[0]) for r in rows)
    print(f"\nqdrant_rag — judge (всего оценено: {total})\n")
    print(f"{'Как считать':<{label_w}}  {'Число':>6}  {'Из':>6}  {'%':>7}")
    print(f"{'-' * label_w}  {'-' * 6}  {'-' * 6}  {'-' * 7}")
    for label, count in rows:
        print(f"{label:<{label_w}}  {count:>6}  {total:>6}  {pct(count, total):>7}")


def print_api_stats(benchmark_rows: list[dict]) -> None:
    total = len(benchmark_rows)
    if total == 0:
        return

    for system, label in (("openwebui", "OpenWebUI"), ("qdrant_rag", "qdrant_rag")):
        ok = sum(1 for r in benchmark_rows if r.get(system, {}).get("status") == "ok")
        err = sum(1 for r in benchmark_rows if r.get(system, {}).get("status") == "error")
        skipped = sum(1 for r in benchmark_rows if r.get(system, {}).get("status") == "skipped")
        print(f"\n{label} — HTTP (всего вопросов: {total})")
        print(f"  ok:      {ok:>4}  ({pct(ok, total)})")
        print(f"  error:   {err:>4}  ({pct(err, total)})")
        if skipped:
            print(f"  skipped: {skipped:>4}  ({pct(skipped, total)})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Проценты по judge_results.jsonl")
    parser.add_argument(
        "--judge",
        type=Path,
        default=None,
        help="judge_results.jsonl (по умолчанию: run-dir/judge_results.jsonl)",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Каталог прогона, напр. istu/results/20260613_185414",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=None,
        help="benchmark_results.jsonl — для статистики HTTP ok/error",
    )
    parser.add_argument(
        "--both-systems",
        action="store_true",
        help="Показать таблицу и для qdrant_rag",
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
    win_counts = Counter(r.get("winner_system", "tie") for r in rows)
    total = len(rows)

    print_openwebui_table(win_counts, total)
    if args.both_systems:
        print_qdrant_table(win_counts, total)

    benchmark_path = args.benchmark
    if benchmark_path is None and args.run_dir:
        benchmark_path = args.run_dir / "benchmark_results.jsonl"
    if benchmark_path and benchmark_path.exists():
        print_api_stats(read_jsonl(benchmark_path))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
