#!/usr/bin/env python3
"""Загрузка файлов корпуса в коллекцию Qdrant через RAG API."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from urllib.parse import quote

import requests

COLLECTION_NAME = "test"
SUPPORTED_SUFFIXES = {".pdf", ".doc", ".docx", ".txt", ".md", ".markdown"}
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO_ROOT / "documents" / "istu_docx_corpus" / "files"
DEFAULT_BASE_URL = "http://localhost:8000"
TERMINAL_JOB_STATUSES = {"completed", "failed"}


def iter_documents(source_dir: Path) -> list[Path]:
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Каталог с документами не найден: {source_dir}")
    files = [
        p
        for p in sorted(source_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    ]
    return files


def ensure_collection(session: requests.Session, base_url: str, name: str) -> None:
    response = session.post(f"{base_url}/collections", json={"name": name}, timeout=60)
    if response.status_code == 201:
        print(f"Коллекция создана: {name}")
        return
    if response.status_code == 409:
        print(f"Коллекция уже существует: {name}")
        return
    response.raise_for_status()


def upload_document(
    session: requests.Session, base_url: str, collection: str, path: Path
) -> dict:
    encoded = quote(collection, safe="")
    url = f"{base_url}/collections/{encoded}/documents"
    with path.open("rb") as handle:
        response = session.post(
            url,
            files={"file": (path.name, handle)},
            timeout=300,
        )
    response.raise_for_status()
    return response.json()


def wait_for_job(
    session: requests.Session,
    base_url: str,
    job_id: str,
    *,
    timeout_sec: float,
    poll_interval_sec: float,
) -> dict:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        response = session.get(f"{base_url}/jobs/{job_id}", timeout=30)
        response.raise_for_status()
        job = response.json()
        status = job.get("status")
        if status in TERMINAL_JOB_STATUSES:
            return job
        time.sleep(poll_interval_sec)
    raise TimeoutError(f"Задача {job_id} не завершилась за {timeout_sec:.0f} с")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Отправка документов на эндпоинт индексации RAG API."
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Базовый URL API (по умолчанию {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Каталог с файлами для загрузки",
    )
    parser.add_argument(
        "--collection",
        default=COLLECTION_NAME,
        help=f"Имя коллекции (по умолчанию «{COLLECTION_NAME}»)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Максимум файлов (0 — без ограничения)",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Не ждать завершения фоновой индексации",
    )
    parser.add_argument(
        "--job-timeout",
        type=float,
        default=3600.0,
        help=(
            "Таймаут ожидания одной задачи индексации в скрипте (сек). "
            "Не путать с EMBED_HTTP_TIMEOUT_SEC в rag-api. "
            "Большой .doc с многими чанками может идти дольше 10 мин."
        ),
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=2.0,
        help="Интервал опроса статуса задачи, секунды",
    )
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    try:
        documents = iter_documents(args.source)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    if args.limit > 0:
        documents = documents[: args.limit]

    if not documents:
        print(f"В {args.source} нет поддерживаемых файлов.", file=sys.stderr)
        return 1

    session = requests.Session()
    try:
        health = session.get(f"{base_url}/health", timeout=10)
        health.raise_for_status()
    except requests.RequestException as exc:
        print(f"API недоступен ({base_url}): {exc}", file=sys.stderr)
        return 1

    ensure_collection(session, base_url, args.collection)

    ok = 0
    failed = 0
    for index, path in enumerate(documents, start=1):
        print(f"[{index}/{len(documents)}] {path.name} … ", end="", flush=True)
        try:
            job = upload_document(session, base_url, args.collection, path)
            job_id = job["id"]
            if args.no_wait:
                print(f"принято (job {job_id})")
                ok += 1
                continue

            result = wait_for_job(
                session,
                base_url,
                job_id,
                timeout_sec=args.job_timeout,
                poll_interval_sec=args.poll_interval,
            )
            status = result.get("status")
            chunks = result.get("chunks_indexed", 0)
            if status == "completed":
                print(f"готово, чанков: {chunks}")
                ok += 1
            else:
                error = result.get("error") or "неизвестная ошибка"
                print(f"ошибка: {error}")
                failed += 1
        except (requests.RequestException, TimeoutError) as exc:
            print(f"ошибка: {exc}")
            failed += 1

    print(f"\nИтого: успешно {ok}, с ошибкой {failed}, всего {len(documents)}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
