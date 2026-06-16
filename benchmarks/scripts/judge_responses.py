#!/usr/bin/env python3
"""OpenAI document-grounded pairwise judge для ответов RAG-систем."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from scripts.config import env, require_env
from scripts.io_utils import append_jsonl, read_jsonl, write_jsonl
from scripts.openai_client import OpenAIHelper

JUDGE_SYSTEM = """\
Ты — беспристрастный эксперт по оценке ответов RAG-систем.
Тебе дан исходный документ, вопрос пользователя и два ответа (A и B).
Ты НЕ знаешь, какой системе принадлежит каждый ответ.

Задача: определить, какой ответ **более соответствует истине по документу**.
Критерии:
- factual correctness (главный критерий)
- отсутствие галлюцинаций
- полнота (если вопрос answerable)
- для unanswerable: корректный отказ лучше выдуманного ответа

Верни JSON:
{
  "winner": "A" | "B" | "tie" | "both_wrong",
  "confidence": 0.0-1.0,
  "reasoning": "обоснование со ссылкой на фрагмент документа",
  "answer_a_faithfulness": 1-5,
  "answer_b_faithfulness": 1-5,
  "answer_a_completeness": 1-5,
  "answer_b_completeness": 1-5
}
"""


def map_winner(winner: str, swapped: bool) -> str:
    if winner in ("tie", "both_wrong"):
        return winner
    if not swapped:
        return "qdrant_rag" if winner == "A" else "openwebui"
    return "openwebui" if winner == "A" else "qdrant_rag"


def judge_pair(helper: OpenAIHelper, row: dict, swapped: bool) -> dict:
    qdrant = row.get("qdrant_rag", {})
    owui = row.get("openwebui", {})
    answer_a = owui["answer"] if swapped else qdrant.get("answer", "")
    answer_b = qdrant.get("answer", "") if swapped else owui.get("answer", "")

    user = (
        f"Документ-источник:\n---\n{row.get('source_text', '')}\n---\n\n"
        f"Вопрос: {row.get('question')}\n"
        f"answerable: {row.get('answerable', True)}\n"
        f"category: {row.get('category', 'factual')}\n\n"
        f"Ответ A:\n{answer_a}\n\n"
        f"Ответ B:\n{answer_b}"
    )
    verdict = helper.chat_json(system=JUDGE_SYSTEM, user=user, model=helper.judge_model)
    verdict["swapped"] = swapped
    verdict["winner_system"] = map_winner(verdict.get("winner", "tie"), swapped)
    if swapped:
        verdict["answer_qdrant_rag_faithfulness"] = verdict.pop("answer_b_faithfulness", None)
        verdict["answer_openwebui_faithfulness"] = verdict.pop("answer_a_faithfulness", None)
        verdict["answer_qdrant_rag_completeness"] = verdict.pop("answer_b_completeness", None)
        verdict["answer_openwebui_completeness"] = verdict.pop("answer_a_completeness", None)
    else:
        verdict["answer_qdrant_rag_faithfulness"] = verdict.pop("answer_a_faithfulness", None)
        verdict["answer_openwebui_faithfulness"] = verdict.pop("answer_b_faithfulness", None)
        verdict["answer_qdrant_rag_completeness"] = verdict.pop("answer_a_completeness", None)
        verdict["answer_openwebui_completeness"] = verdict.pop("answer_b_completeness", None)
    return verdict


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenAI pairwise judge")
    parser.add_argument("--input", type=Path, required=True, help="benchmark_results.jsonl")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    require_env("OPENAI_API_KEY")
    rows = read_jsonl(args.input)
    if args.limit > 0:
        rows = rows[: args.limit]

    output = args.output or args.input.parent / "judge_results.jsonl"
    if output.exists():
        output.unlink()

    seed = int(env("BENCHMARK_SEED", "42"))
    random.seed(seed)
    helper = OpenAIHelper()

    judged: list[dict] = []
    for i, row in enumerate(rows, start=1):
        if row.get("qdrant_rag", {}).get("status") == "error":
            continue
        if row.get("openwebui", {}).get("status") not in ("ok", None):
            if row.get("openwebui", {}).get("status") == "skipped":
                continue

        swapped = random.random() < 0.5
        print(f"[{i}/{len(rows)}] judging {row.get('id')} (swapped={swapped})")
        verdict = judge_pair(helper, row, swapped)
        record = {
            "id": row.get("id"),
            "question": row.get("question"),
            "category": row.get("category"),
            "answerable": row.get("answerable", True),
            **verdict,
        }
        judged.append(record)
        append_jsonl(output, record)

    write_jsonl(output, judged)
    print(f"Judge results: {output}")
    print(f"OpenAI tokens: {helper.usage_summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
