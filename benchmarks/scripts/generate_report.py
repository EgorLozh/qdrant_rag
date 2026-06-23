#!/usr/bin/env python3
"""Генерация markdown-отчёта по результатам бенчмарка."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from scripts.io_utils import read_json, read_jsonl
from scripts.judge_responses import SCORE_DIMENSIONS
from scripts.systems import BENCHMARK_SYSTEMS, SYSTEM_LABELS


def pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def fmt_float(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.2f}"


def _overall_gap(row: dict) -> float:
    scores = row.get("scores", {})
    overalls = [
        float(s["overall"])
        for s in scores.values()
        if isinstance(s, dict) and s.get("overall") is not None
    ]
    if len(overalls) < 2:
        return 0.0
    return max(overalls) - min(overalls)


def _systems_from_metrics(metrics: dict, benchmark_rows: list[dict]) -> tuple[str, ...]:
    ret = metrics.get("retrieval", {})
    from_ret = [s for s in BENCHMARK_SYSTEMS if s in ret]
    if from_ret:
        return tuple(from_ret)
    return tuple(s for s in BENCHMARK_SYSTEMS if benchmark_rows and s in benchmark_rows[0])


def generate_report(run_dir: Path) -> str:
    metrics_path = run_dir / "metrics_summary.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Нет metrics_summary.json в {run_dir}")

    metrics = read_json(metrics_path)
    judge_rows = read_jsonl(run_dir / "judge_results.jsonl")
    benchmark_rows = read_jsonl(run_dir / "benchmark_results.jsonl")
    systems = _systems_from_metrics(metrics, benchmark_rows)

    snap_dir = run_dir.parent.parent / "config_snapshot"
    snap_files = {
        "qdrant_rag": snap_dir / "qdrant_rag.json",
        "openwebui": snap_dir / "openwebui.json",
        "cursor_cli_rag": snap_dir / "cursor_cli_rag.json",
    }

    lines = [
        "# Отчёт: сравнение RAG-систем (ИЖГТУ)",
        "",
        f"**Дата:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  ",
        f"**Run ID:** `{run_dir.name}`  ",
        f"**Вопросов:** {len(benchmark_rows)}  ",
        f"**Оценено judge:** {len(judge_rows)}  ",
        f"**Системы:** {', '.join(SYSTEM_LABELS.get(s, s) for s in systems)}  ",
        "",
        "## 1. Конфигурации",
        "",
    ]

    for system in systems:
        snap = snap_files.get(system)
        if snap and snap.exists():
            lines.append(f"- {SYSTEM_LABELS.get(system, system)} snapshot: `{snap}`")

    lines.extend(["", "## 2. Retrieval", ""])
    ret = metrics.get("retrieval", {})
    lines.append("| Система | Hit@K | MRR | Evidence Recall |")
    lines.append("|---------|-------|-----|-----------------|")
    for system in systems:
        m = ret.get(system, {})
        label = SYSTEM_LABELS.get(system, system)
        lines.append(
            f"| {label} | {pct(m.get('hit_at_k'))} | {fmt_float(m.get('mrr'))} | "
            f"{pct(m.get('evidence_recall'))} |"
        )

    lines.extend(["", "## 3. OpenAI Judge (рубрика 1–10)", ""])
    judge = metrics.get("judge", {})
    judge_systems: tuple[str, ...] = ()
    if judge:
        dim_labels = {
            "faithfulness": "Достоверность",
            "completeness": "Полнота",
            "relevance": "Релевантность",
            "refusal": "Корректность отказа",
            "overall": "Общая оценка",
        }
        judge_systems = tuple(s for s in systems if s in judge.get("avg_scores", {}))
        header = "| Система | " + " | ".join(dim_labels[d] for d in SCORE_DIMENSIONS) + " |"
        sep = "|---------|" + "|".join("---" for _ in SCORE_DIMENSIONS) + "|"
        lines.append(header)
        lines.append(sep)
        for system in judge_systems:
            scores = judge.get("avg_scores", {}).get(system, {})
            cells = " | ".join(fmt_float(scores.get(d)) for d in SCORE_DIMENSIONS)
            lines.append(f"| {SYSTEM_LABELS.get(system, system)} | {cells} |")

        unans = judge.get("unanswerable", {})
        if unans.get("count", 0) > 0:
            lines.extend(
                [
                    "",
                    f"### Вопросы без ответа в документе (n={unans['count']}) — средняя оценка отказа",
                    "",
                    "| Система | Корректность отказа |",
                    "|---------|----------------------|",
                ]
            )
            for system in judge_systems:
                ref = unans.get("avg_refusal", {}).get(system)
                lines.append(f"| {SYSTEM_LABELS.get(system, system)} | {fmt_float(ref)} |")

        by_cat = judge.get("by_category", {})
        if by_cat and judge_systems:
            lines.extend(["", "### Средняя общая оценка по категориям", ""])
            header_cols = " | ".join(SYSTEM_LABELS.get(s, s) for s in judge_systems)
            lines.append(f"| Категория | {header_cols} |")
            lines.append("|" + "---|" * (len(judge_systems) + 1))
            for cat, cat_systems in sorted(by_cat.items()):
                cells = " | ".join(
                    fmt_float(cat_systems.get(s, {}).get("overall")) for s in judge_systems
                )
                lines.append(f"| {cat} | {cells} |")

    lines.extend(["", "## 4. Latency (ms)", ""])
    lat = metrics.get("latency_ms", {})
    lines.append("| Система | p50 | p95 | mean |")
    lines.append("|---------|-----|-----|------|")
    for system in systems:
        s = lat.get(system) or {}
        lines.append(
            f"| {SYSTEM_LABELS.get(system, system)} | {s.get('p50', '—')} | "
            f"{s.get('p95', '—')} | {s.get('mean', '—')} |"
        )

    lines.extend(["", "## 5. Примеры (наибольший разрыв общей оценки)", ""])
    examples = sorted(judge_rows, key=_overall_gap, reverse=True)[:5]
    for ex in examples:
        scores = ex.get("scores", {})
        lines.extend(
            [
                f"### {ex.get('id')} — разрыв общей оценки: {_overall_gap(ex):.0f}",
                "",
                f"**Вопрос:** {ex.get('question')}",
                "",
            ]
        )
        for system in judge_systems if judge else ():
            s = scores.get(system, {})
            lines.extend(
                [
                    f"**{SYSTEM_LABELS.get(system, system)}** "
                    f"(общая оценка={s.get('overall', '—')}): {s.get('reasoning', '')}",
                    "",
                ]
            )

    lines.extend(
        [
            "## 6. Выводы",
            "",
            "_Заполните после анализа: сравните средние по рубрике и разрывы по категориям._",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Генерация markdown-отчёта")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    try:
        report = generate_report(args.run_dir)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    output = args.output or args.run_dir / "report.md"
    output.write_text(report, encoding="utf-8")
    print(f"Report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
