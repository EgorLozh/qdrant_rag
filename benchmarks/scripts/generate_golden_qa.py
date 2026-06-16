#!/usr/bin/env python3
"""Генерация golden Q&A через OpenAI из корпуса ИЖГТУ."""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from scripts.config import (
    corpus_manifest_path,
    env,
    golden_qa_candidates_path,
    require_env,
)
from scripts.io_utils import write_jsonl
from scripts.openai_client import OpenAIHelper

GENERATION_SYSTEM = """\
Ты создаёшь тестовые пары вопрос-ответ для оценки RAG-систем по документам ИЖГТУ.
Правила:
- Каждый ответ должен однозначно следовать из предоставленного текста документа.
- Не добавляй информацию вне документа.
- Вопросы формулируй как реальный пользователь (на русском).
- evidence_span — дословная цитата из документа, подтверждающая ответ.
- category: factual | procedural | definition
Верни JSON: {"items": [{"question", "reference_answer", "evidence_span", "category"}]}
"""

UNANSWERABLE_SYSTEM = """\
Ты создаёшь вопросы, на которые НЕЛЬЗЯ ответить по данному тексту документа.
Вопрос должен звучать правдоподобно, но информации в тексте недостаточно.
Верни JSON: {"items": [{"question", "reference_answer": "", "evidence_span": "", "category": "unanswerable"}]}
"""


@dataclass(frozen=True)
class GenJob:
    job_id: int
    filename: str
    source_text: str
    n_questions: int
    unanswerable: bool = False
    label: str = ""


def chunk_text(text: str, max_chars: int = 6000) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    overlap = 500
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def load_texts(manifest_path: Path) -> dict[str, str]:
    texts_path = manifest_path.parent / "corpus_texts.json"
    if texts_path.exists():
        return json.loads(texts_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {f["filename"]: f.get("text", "") for f in manifest.get("files", [])}


def rows_from_response(
    result: dict,
    *,
    filename: str,
    source_text: str,
    unanswerable: bool,
) -> list[dict]:
    items = result.get("items", [])
    rows: list[dict] = []
    for item in items:
        rows.append(
            {
                "question": item.get("question", "").strip(),
                "reference_answer": item.get("reference_answer", "").strip(),
                "evidence_spans": [item.get("evidence_span", "").strip()]
                if item.get("evidence_span")
                else [],
                "source_files": [filename],
                "source_text": source_text,
                "category": item.get("category", "unanswerable" if unanswerable else "factual"),
                "answerable": not unanswerable,
            }
        )
    return rows


def run_job(helper: OpenAIHelper, job: GenJob) -> tuple[GenJob, list[dict]]:
    system = UNANSWERABLE_SYSTEM if job.unanswerable else GENERATION_SYSTEM
    user = (
        f"Документ ({job.filename}):\n---\n{job.source_text}\n---\n"
        f"Сгенерируй {job.n_questions} пар."
    )
    result = helper.chat_json(system=system, user=user)
    rows = rows_from_response(
        result,
        filename=job.filename,
        source_text=job.source_text,
        unanswerable=job.unanswerable,
    )
    return job, rows


def build_jobs(
    filenames: list[str],
    texts: dict[str, str],
    *,
    questions_per_doc: int,
    unanswerable_count: int,
) -> list[GenJob]:
    jobs: list[GenJob] = []
    job_id = 0

    for doc_idx, filename in enumerate(filenames, start=1):
        text = texts.get(filename, "").strip()
        if not text:
            continue
        chunks = chunk_text(text)
        for chunk_idx, chunk in enumerate(chunks, start=1):
            job_id += 1
            jobs.append(
                GenJob(
                    job_id=job_id,
                    filename=filename,
                    source_text=chunk,
                    n_questions=questions_per_doc,
                    label=f"[{doc_idx}/{len(filenames)}] {filename} chunk {chunk_idx}/{len(chunks)}",
                )
            )

    random.seed(42)
    for filename in random.sample(filenames, min(len(filenames), unanswerable_count)):
        text = texts.get(filename, "").strip()
        if not text:
            continue
        job_id += 1
        jobs.append(
            GenJob(
                job_id=job_id,
                filename=filename,
                source_text=chunk_text(text)[0],
                n_questions=1,
                unanswerable=True,
                label=f"unanswerable ← {filename}",
            )
        )

    return jobs


def main() -> int:
    parser = argparse.ArgumentParser(description="Генерация golden Q&A через OpenAI")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--questions-per-doc", type=int, default=2)
    parser.add_argument("--unanswerable-count", type=int, default=15)
    parser.add_argument("--limit-docs", type=int, default=0, help="0 = все документы")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=int(env("OPENAI_CONCURRENCY", "8")),
        help="Параллельных запросов к OpenAI (учитывайте RPM/TPM лимит аккаунта)",
    )
    args = parser.parse_args()

    require_env("OPENAI_API_KEY")
    manifest_path = args.manifest or corpus_manifest_path()
    output = args.output or golden_qa_candidates_path()

    if not manifest_path.exists():
        print(f"Сначала запустите inventory_corpus.py. Нет файла: {manifest_path}", file=sys.stderr)
        return 1

    texts = load_texts(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    filenames = [f["filename"] for f in manifest.get("files", []) if f.get("parse_ok")]
    if args.limit_docs > 0:
        filenames = filenames[: args.limit_docs]

    jobs = build_jobs(
        filenames,
        texts,
        questions_per_doc=args.questions_per_doc,
        unanswerable_count=args.unanswerable_count,
    )

    helper = OpenAIHelper()
    concurrency = max(1, args.concurrency)
    print(
        f"Модель: {helper.generation_model} | документов: {len(filenames)} | "
        f"вопросов/чанк: {args.questions_per_doc} | "
        f"задач: {len(jobs)} | concurrency: {concurrency}",
        flush=True,
    )

    results_by_job: dict[int, list[dict]] = {}
    done = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(run_job, helper, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            done += 1
            try:
                finished_job, rows = future.result()
                results_by_job[finished_job.job_id] = rows
                print(
                    f"[{done}/{len(jobs)}] {job.label} → +{len(rows)} пар",
                    flush=True,
                )
            except Exception as exc:
                failed += 1
                print(f"[{done}/{len(jobs)}] {job.label} → ОШИБКА: {exc}", file=sys.stderr, flush=True)

    all_rows: list[dict] = []
    counter = 0
    for job in sorted(jobs, key=lambda j: j.job_id):
        for row in results_by_job.get(job.job_id, []):
            counter += 1
            row["id"] = f"istu_{counter:04d}"
            if job.unanswerable:
                row["answerable"] = False
                row["category"] = "unanswerable"
            all_rows.append(row)

    write_jsonl(output, all_rows)
    print(f"\nГотово: {len(all_rows)} кандидатов → {output}")
    print(
        f"API-вызовов: {len(jobs)} | ошибок: {failed} | "
        f"OpenAI tokens: {helper.usage_summary()}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
