#!/usr/bin/env python3
"""Валидация golden Q&A: evidence spans + OpenAI self-check."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from scripts.config import golden_qa_candidates_path, golden_qa_path, require_env
from scripts.io_utils import read_jsonl, write_jsonl
from scripts.openai_client import OpenAIHelper

VALIDATION_SYSTEM = """\
Ты проверяешь качество тестовой пары вопрос-ответ для RAG-бенчмарка.
Оцени, можно ли однозначно ответить на вопрос по данному тексту документа.
Для unanswerable: вопрос НЕ должен иметь ответа в тексте.
Верни JSON: {
  "valid": true/false,
  "reason": "кратко",
  "ambiguous": true/false
}
"""


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def evidence_found(source_text: str, spans: list[str]) -> bool:
    if not spans:
        return not spans  # unanswerable may have empty spans
    norm_source = normalize(source_text)
    for span in spans:
        if span and normalize(span) in norm_source:
            return True
    # fuzzy: first 40 chars of span
    for span in spans:
        snippet = normalize(span)[:40]
        if len(snippet) >= 20 and snippet in norm_source:
            return True
    return False


def openai_validate(helper: OpenAIHelper, row: dict) -> dict:
    user = (
        f"Документ:\n---\n{row.get('source_text', '')}\n---\n"
        f"Вопрос: {row.get('question')}\n"
        f"Эталонный ответ: {row.get('reference_answer')}\n"
        f"answerable: {row.get('answerable', True)}\n"
        f"category: {row.get('category')}"
    )
    return helper.chat_json(system=VALIDATION_SYSTEM, user=user, model=helper.judge_model)


def dedupe_questions(rows: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique: list[dict] = []
    for row in rows:
        key = normalize(row.get("question", ""))
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def main() -> int:
    parser = argparse.ArgumentParser(description="Валидация golden Q&A")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--skip-openai", action="store_true", help="Только локальные проверки")
    args = parser.parse_args()

    input_path = args.input or golden_qa_candidates_path()
    output_path = args.output or golden_qa_path()

    if not input_path.exists():
        print(f"Нет входного файла: {input_path}", file=sys.stderr)
        return 1

    rows = read_jsonl(input_path)
    helper = OpenAIHelper() if not args.skip_openai else None

    valid_rows: list[dict] = []
    rejected: list[dict] = []

    for row in rows:
        question = row.get("question", "").strip()
        source_text = row.get("source_text", "")
        if not question or not source_text:
            rejected.append({**row, "reject_reason": "empty question or source_text"})
            continue

        answerable = row.get("answerable", True)
        spans = row.get("evidence_spans") or []

        if answerable and not evidence_found(source_text, spans):
            rejected.append({**row, "reject_reason": "evidence_span not in source_text"})
            continue

        if helper and not args.skip_openai:
            require_env("OPENAI_API_KEY")
            verdict = openai_validate(helper, row)
            if not verdict.get("valid") or verdict.get("ambiguous"):
                rejected.append(
                    {**row, "reject_reason": verdict.get("reason", "openai rejected")}
                )
                continue

        valid_rows.append(row)

    valid_rows = dedupe_questions(valid_rows)
    write_jsonl(output_path, valid_rows)

    reject_log = output_path.parent / "golden_qa_rejected.jsonl"
    write_jsonl(reject_log, rejected)

    print(f"Valid: {len(valid_rows)} → {output_path}")
    print(f"Rejected: {len(rejected)} → {reject_log}")
    if helper:
        print(f"OpenAI tokens: {helper.usage_summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
