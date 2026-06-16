#!/usr/bin/env python3
"""Генерация markdown-отчёта по результатам бенчмарка."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from scripts.io_utils import read_json, read_jsonl


def pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def fmt_float(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.3f}"


def generate_report(run_dir: Path) -> str:
    metrics_path = run_dir / "metrics_summary.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Нет metrics_summary.json в {run_dir}")

    metrics = read_json(metrics_path)
    judge_rows = read_jsonl(run_dir / "judge_results.jsonl")
    benchmark_rows = read_jsonl(run_dir / "benchmark_results.jsonl")

    qdrant_snap = run_dir.parent.parent / "config_snapshot" / "qdrant_rag.json"
    owui_snap = run_dir.parent.parent / "config_snapshot" / "openwebui.json"

    lines = [
        "# Отчёт: сравнение RAG qdrant_rag vs OpenWebUI (ИЖГТУ)",
        "",
        f"**Дата:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  ",
        f"**Run ID:** `{run_dir.name}`  ",
        f"**Вопросов:** {len(benchmark_rows)}  ",
        f"**Оценено judge:** {len(judge_rows)}  ",
        "",
        "## 1. Конфигурации",
        "",
    ]

    if qdrant_snap.exists():
        lines.append(f"- qdrant_rag snapshot: `{qdrant_snap}`")
    if owui_snap.exists():
        lines.append(f"- OpenWebUI snapshot: `{owui_snap}`")

    lines.extend(["", "## 2. Retrieval", ""])
    ret = metrics.get("retrieval", {})
    lines.append("| Система | Hit@K | MRR | Evidence Recall |")
    lines.append("|---------|-------|-----|-----------------|")
    for system in ("qdrant_rag", "openwebui"):
        m = ret.get(system, {})
        lines.append(
            f"| {system} | {pct(m.get('hit_at_k'))} | {fmt_float(m.get('mrr'))} | "
            f"{pct(m.get('evidence_recall'))} |"
        )

    lines.extend(["", "## 3. OpenAI Judge (pairwise)", ""])
    judge = metrics.get("judge", {})
    if judge:
        win_rate = judge.get("win_rate", {})
        lines.append("| Исход | Доля |")
        lines.append("|-------|------|")
        for outcome, rate in sorted(win_rate.items()):
            lines.append(f"| {outcome} | {pct(rate)} |")

        lines.extend(["", "### Faithfulness / Completeness (среднее 1–5)", ""])
        lines.append("| Система | Faithfulness | Completeness |")
        lines.append("|---------|--------------|--------------|")
        for system in ("qdrant_rag", "openwebui"):
            faith = judge.get("avg_faithfulness", {}).get(system)
            comp = judge.get("avg_completeness", {}).get(system)
            lines.append(f"| {system} | {fmt_float(faith)} | {fmt_float(comp)} |")

        by_cat = judge.get("by_category", {})
        if by_cat:
            lines.extend(["", "### Win-rate по категориям", ""])
            for cat, counts in by_cat.items():
                total = sum(counts.values())
                parts = ", ".join(f"{k}: {v}/{total}" for k, v in counts.items())
                lines.append(f"- **{cat}**: {parts}")

    lines.extend(["", "## 4. Latency (ms)", ""])
    lat = metrics.get("latency_ms", {})
    lines.append("| Система | p50 | p95 | mean |")
    lines.append("|---------|-----|-----|------|")
    for system in ("qdrant_rag", "openwebui"):
        s = lat.get(system) or {}
        lines.append(
            f"| {system} | {s.get('p50', '—')} | {s.get('p95', '—')} | {s.get('mean', '—')} |"
        )

    lines.extend(["", "## 5. Примеры (judge reasoning)", ""])
    examples = sorted(judge_rows, key=lambda r: r.get("confidence", 0), reverse=True)[:5]
    for ex in examples:
        lines.extend(
            [
                f"### {ex.get('id')} — winner: **{ex.get('winner_system')}**",
                "",
                f"**Вопрос:** {ex.get('question')}",
                "",
                f"**Reasoning:** {ex.get('reasoning', '')}",
                "",
            ]
        )

    lines.extend(
        [
            "## 6. Выводы",
            "",
            "_Заполните после анализа: какая система точнее на документах ИЖГТУ и почему._",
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
