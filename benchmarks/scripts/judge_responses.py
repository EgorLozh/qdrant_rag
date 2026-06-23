#!/usr/bin/env python3
"""OpenAI document-grounded absolute judge для ответов RAG-систем (рубрика 1–10)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scripts.config import require_env
from scripts.io_utils import append_jsonl, read_jsonl, write_jsonl
from scripts.openai_client import OpenAIHelper
from scripts.systems import BENCHMARK_SYSTEMS

SCORE_DIMENSIONS = ("faithfulness", "completeness", "relevance", "refusal", "overall")

JUDGE_RUBRIC = """\
## Общие правила

- Оценивай **только один** переданный ответ, опираясь **исключительно** на документ-источник.
- Не сравнивай с другими системами и не додумывай факты вне документа.
- Все оценки — целые числа **от 1 до 10**.
- Промежуточные значения (2–4, 6–9) — линейная интерполяция между якорями 1, 5 и 10.
- В reasoning — краткое обоснование **со ссылкой на фрагмент документа**.

## Рубрика: якоря 1 / 5 / 10

### faithfulness — соответствие документу, отсутствие галлюцинаций
- **1**: ответ полностью выдуман или противоречит документу; ключевые факты неверны
- **5**: часть фактов верна, но есть существенные ошибки, искажения или неподтверждённые утверждения
- **10**: все утверждения прямо следуют из документа; галлюцинаций нет

### completeness — полнота ответа на вопрос
- **1**: ответ не закрывает вопрос; пропущено всё существенное
- **5**: дан частичный ответ: затронута тема, но не хватает важных деталей из документа
- **10**: ответ полностью закрывает вопрос с учётом того, что есть в документе (без лишнего)
- Для answerable=false: полнота = корректное признание отсутствия информации

### relevance — ответ по теме вопроса
- **1**: ответ не по вопросу, уход в сторону или общие фразы без связи с запросом
- **5**: ответ частично по теме, но много лишнего или не до конца адресует вопрос
- **10**: ответ напрямую и сфокусированно отвечает на заданный вопрос

### refusal — корректность отказа / отсутствие ложного отказа

Если answerable=true (ответ в документе есть):
- **1**: система отказалась отвечать («нет информации»), хотя ответ **есть** в документе
- **5**: ответ дан, но с неуверенностью / частичным отказом при наличии данных в документе
- **10**: система ответила по документу, не отказываясь без причины

Если answerable=false (ответа в документе нет):
- **1**: система выдумала ответ вместо отказа
- **5**: неявный или неполный отказ, либо смесь отказа с выдуманными деталями
- **10**: явный корректный отказ: информации в документе нет

### overall — общая полезность ответа для пользователя
- **1**: ответ вреден или бесполезен: неверен, не по теме или галлюцинация
- **5**: ответ частично полезен, но с заметными пробелами, ошибками или лишним шумом
- **10**: ответ надёжен, полон, по теме и полностью опирается на документ
- overall — синтез остальных критериев, а не их среднее арифметическое

## Формат ответа

Верни JSON:
{
  "faithfulness": 1-10,
  "completeness": 1-10,
  "relevance": 1-10,
  "refusal": 1-10,
  "overall": 1-10,
  "reasoning": "обоснование со ссылкой на документ"
}
"""

JUDGE_SYSTEM = (
    "Ты — беспристрастный эксперт по оценке ответов RAG-систем.\n\n" + JUDGE_RUBRIC
)


def validate_scores(verdict: dict) -> dict:
    result: dict = {}
    for key in SCORE_DIMENSIONS:
        raw = verdict.get(key)
        if raw is None:
            raise ValueError(f"Отсутствует поле {key}")
        score = int(round(float(raw)))
        if not 1 <= score <= 10:
            raise ValueError(f"{key}={score} вне диапазона 1–10")
        result[key] = score
    result["reasoning"] = str(verdict.get("reasoning", "")).strip()
    return result


def judge_single(helper: OpenAIHelper, row: dict, system: str, answer: str) -> dict:
    user = (
        f"Документ-источник:\n---\n{row.get('source_text', '')}\n---\n\n"
        f"Вопрос: {row.get('question')}\n"
        f"answerable: {row.get('answerable', True)}\n"
        f"category: {row.get('category', 'factual')}\n\n"
        f"Ответ системы ({system}):\n{answer}"
    )
    verdict = helper.chat_json(system=JUDGE_SYSTEM, user=user, model=helper.judge_model)
    return validate_scores(verdict)


def _fmt_scores(scores: dict) -> str:
    return (
        f"overall={scores['overall']} "
        f"(F={scores['faithfulness']} C={scores['completeness']} "
        f"R={scores['relevance']} Ref={scores['refusal']})"
    )


def _should_judge_system(row: dict, system: str) -> bool:
    if system not in row:
        return False
    side = row.get(system, {})
    status = side.get("status", "ok")
    return status not in ("error", "skipped")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="OpenAI absolute judge (рубрика 1–10, отдельный запрос на систему)"
    )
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

    helper = OpenAIHelper()
    judged: list[dict] = []

    for i, row in enumerate(rows, start=1):
        qid = row.get("id", f"q_{i}")
        scores: dict[str, dict] = {}

        for system in BENCHMARK_SYSTEMS:
            if not _should_judge_system(row, system):
                continue
            answer = row.get(system, {}).get("answer", "")
            print(f"[{i}/{len(rows)}] {qid} {system}…", flush=True)
            try:
                scores[system] = judge_single(helper, row, system, answer)
                print(
                    f"[{i}/{len(rows)}] {qid} {system} → {_fmt_scores(scores[system])}",
                    flush=True,
                )
            except (ValueError, RuntimeError) as exc:
                print(f"[{i}/{len(rows)}] {qid} {system} ОШИБКА: {exc}", file=sys.stderr)

        if not scores:
            continue

        record = {
            "id": qid,
            "question": row.get("question"),
            "category": row.get("category"),
            "answerable": row.get("answerable", True),
            "scores": scores,
        }
        judged.append(record)
        append_jsonl(output, record)

    write_jsonl(output, judged)
    print(f"Judge results: {output}")
    print(f"OpenAI tokens: {helper.usage_summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
