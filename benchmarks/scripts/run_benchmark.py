#!/usr/bin/env python3
"""Прогон golden Q&A через qdrant_rag и OpenWebUI."""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import httpx

from scripts.config import env, golden_qa_path, new_run_dir, openwebui_timeout, qdrant_rag_timeout
from scripts.io_utils import read_jsonl, write_json, write_jsonl
from scripts.openwebui_auth import (
    OpenWebUIAuthError,
    OpenWebUISession,
    build_openwebui_session,
    create_openwebui_client,
    validate_openwebui_session,
)


@dataclass(frozen=True)
class BenchmarkConfig:
    top_k: int
    qdrant_url: str
    collection: str
    owui_url: str
    owui_session: OpenWebUISession | None
    owui_kb: str
    skip_openwebui: bool
    retrieval_only: bool


def query_qdrant_rag(
    client: httpx.Client, base_url: str, collection: str, question: str, top_k: int
) -> dict:
    base_url = base_url.rstrip("/")
    t0 = time.perf_counter()
    resp = client.post(
        f"{base_url}/collections/{collection}/query",
        json={"question": question, "top_k": top_k},
        timeout=qdrant_rag_timeout(),
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    resp.raise_for_status()
    data = resp.json()
    return {
        "answer": data.get("answer", ""),
        "sources": [s for s in data.get("sources", [])],
        "latency_ms": round(latency_ms, 1),
        "status": "ok",
    }


def retrieve_qdrant_rag(
    client: httpx.Client, base_url: str, collection: str, question: str, top_k: int
) -> dict:
    base_url = base_url.rstrip("/")
    t0 = time.perf_counter()
    resp = client.post(
        f"{base_url}/collections/{collection}/retrieve",
        json={"question": question, "top_k": top_k},
        timeout=qdrant_rag_timeout(300),
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    resp.raise_for_status()
    data = resp.json()
    return {
        "sources": data.get("sources", []),
        "latency_ms": round(latency_ms, 1),
        "status": "ok",
    }


def query_openwebui(
    client: httpx.Client,
    base_url: str,
    session: OpenWebUISession,
    kb_id: str,
    question: str,
) -> dict:
    base_url = base_url.rstrip("/")
    headers = session.auth_headers()
    body = {
        "model": env("OPENWEBUI_MODEL", ""),
        "messages": [{"role": "user", "content": question}],
        "files": [{"type": "collection", "id": kb_id}] if kb_id else [],
        "stream": False,
    }
    if not body["model"]:
        del body["model"]

    owui_timeout = openwebui_timeout()
    t0 = time.perf_counter()
    resp = client.post(
        f"{base_url}/api/chat/completions",
        json=body,
        headers=headers,
        timeout=owui_timeout,
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    resp.raise_for_status()
    data = resp.json()

    answer = ""
    sources: list[dict] = []
    if "choices" in data:
        answer = data["choices"][0].get("message", {}).get("content", "")
    for key in ("sources", "documents", "citations"):
        if key in data and isinstance(data[key], list):
            sources = data[key]
            break

    return {
        "answer": answer,
        "sources": sources,
        "latency_ms": round(latency_ms, 1),
        "status": "ok",
        "raw": data,
    }


def _fmt_duration(ms: float | None) -> str:
    if ms is None:
        return "?"
    if ms >= 1000:
        return f"{ms / 1000:.1f}s"
    return f"{ms:.0f}ms"


def _fmt_side(result: dict) -> str:
    status = result.get("status", "ok")
    dur = _fmt_duration(result.get("latency_ms"))
    if status == "error":
        err = str(result.get("error", ""))
        if "401" in err:
            label = "401 Unauthorized"
        elif "403" in err:
            label = "403 Forbidden"
        elif "504" in err:
            label = "504 timeout"
        elif "502" in err:
            label = "502 bad gateway"
        elif "503" in err:
            label = "503 unavailable"
        else:
            label = "ERROR"
        return f"{label} ({dur})" if result.get("latency_ms") is not None else label
    if status == "skipped":
        return "skipped"
    return dur


def validate_connectivity(cfg: BenchmarkConfig) -> list[str]:
    """Проверка до прогона — не тратить часы на 401."""
    errors: list[str] = []
    with httpx.Client(timeout=30) as client:
        try:
            resp = client.get(f"{cfg.qdrant_url.rstrip('/')}/health")
            if resp.status_code != 200:
                errors.append(f"qdrant_rag /health → HTTP {resp.status_code}")
        except httpx.HTTPError as exc:
            errors.append(f"qdrant_rag недоступен: {exc}")

        if cfg.skip_openwebui or not cfg.owui_url or not cfg.owui_session:
            return errors

        try:
            validate_openwebui_session(cfg.owui_url, cfg.owui_session)
            if not env("OPENWEBUI_MODEL", "").strip():
                print(
                    "WARN: OPENWEBUI_MODEL не задан — укажите id модели из OpenWebUI",
                    file=sys.stderr,
                )
        except OpenWebUIAuthError as exc:
            errors.append(str(exc))
    return errors


def _query_qdrant_safe(client: httpx.Client, cfg: BenchmarkConfig, question: str) -> dict:
    t0 = time.perf_counter()
    try:
        if cfg.retrieval_only:
            return retrieve_qdrant_rag(
                client, cfg.qdrant_url, cfg.collection, question, cfg.top_k
            )
        return query_qdrant_rag(client, cfg.qdrant_url, cfg.collection, question, cfg.top_k)
    except httpx.HTTPError as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "status": "error",
            "error": str(exc),
            "answer": "",
            "sources": [],
            "latency_ms": latency_ms,
        }


_owui_semaphore: threading.Semaphore | None = None


def _owui_concurrency_limit() -> threading.Semaphore:
    global _owui_semaphore
    if _owui_semaphore is None:
        limit = max(1, int(env("OPENWEBUI_CONCURRENCY", "1")))
        _owui_semaphore = threading.Semaphore(limit)
    return _owui_semaphore


def _query_owui_safe(cfg: BenchmarkConfig, question: str) -> dict:
    if cfg.skip_openwebui or not (cfg.owui_url and cfg.owui_session and cfg.owui_kb):
        return {"status": "skipped", "answer": "", "sources": []}

    with _owui_concurrency_limit():
        t0 = time.perf_counter()
        try:
            with create_openwebui_client(cfg.owui_session) as client:
                return query_openwebui(
                    client, cfg.owui_url, cfg.owui_session, cfg.owui_kb, question
                )
        except httpx.HTTPError as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            return {
                "status": "error",
                "error": str(exc),
                "answer": "",
                "sources": [],
                "latency_ms": latency_ms,
            }


def process_row(index: int, row: dict, cfg: BenchmarkConfig, total: int) -> tuple[int, dict]:
    """Один вопрос: qdrant_rag и OpenWebUI параллельно."""
    qid = row.get("id", f"q_{index}")
    question = row["question"]
    preview = question[:50]
    print(f"[{index}/{total}] {qid}: запрос… | {preview}…", flush=True)

    t0_row = time.perf_counter()
    qdrant_result: dict = {}
    owui_result: dict = {}

    with httpx.Client() as client:
        with ThreadPoolExecutor(max_workers=2) as inner:
            fut_qdrant = inner.submit(_query_qdrant_safe, client, cfg, question)
            fut_owui = inner.submit(_query_owui_safe, cfg, question)
            pending = {fut_qdrant: "qdrant", fut_owui: "openwebui"}
            for fut in as_completed(pending):
                side = pending[fut]
                result = fut.result()
                if side == "qdrant":
                    qdrant_result = result
                else:
                    owui_result = result
                print(
                    f"[{index}/{total}] {qid}: {side} → {_fmt_side(result)}",
                    flush=True,
                )

    total_ms = round((time.perf_counter() - t0_row) * 1000, 1)
    entry = {**row, "qdrant_rag": qdrant_result, "openwebui": owui_result}
    print(
        f"[{index}/{total}] {qid}: готово за {_fmt_duration(total_ms)} "
        f"(qdrant={_fmt_side(qdrant_result)}, owui={_fmt_side(owui_result)}) | {preview}…",
        flush=True,
    )
    if owui_result.get("status") == "error" and "401" in str(owui_result.get("error", "")):
        print(
            "      ↳ OpenWebUI 401 — BASIC_AUTH (сайт) и/или OPENWEBUI_API_KEY (API)",
            file=sys.stderr,
        )
    elif owui_result.get("status") == "error" and "504" in str(owui_result.get("error", "")):
        print(
            "      ↳ OpenWebUI 504 — шлюз оборвал долгий RAG-запрос; "
            "попробуйте OPENWEBUI_CONCURRENCY=1 или увеличьте proxy_read_timeout на nginx",
            file=sys.stderr,
        )
    return index, entry


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Прогон бенчмарка RAG")
    parser.add_argument("--golden", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-openwebui", action="store_true")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=int(env("BENCHMARK_CONCURRENCY", "4")),
        help="Сколько вопросов обрабатывать параллельно",
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Не проверять API перед прогоном",
    )
    args = parser.parse_args()

    golden_path = args.golden or golden_qa_path()
    if not golden_path.exists():
        print(f"Нет golden Q&A: {golden_path}. Запустите validate_golden_qa.py", file=sys.stderr)
        return 1

    rows = read_jsonl(golden_path)
    if args.limit > 0:
        rows = rows[: args.limit]

    seed = int(env("BENCHMARK_SEED", "42"))
    random.seed(seed)
    random.shuffle(rows)

    run_dir = args.run_dir or new_run_dir()

    owui_session: OpenWebUISession | None = None
    if not args.skip_openwebui and env("OPENWEBUI_URL", ""):
        try:
            owui_session = build_openwebui_session()
            validate_openwebui_session(env("OPENWEBUI_URL", ""), owui_session)
            print("OpenWebUI: OK (Basic Auth + API key)", flush=True)
        except OpenWebUIAuthError as exc:
            print(f"OpenWebUI auth FAIL: {exc}", file=sys.stderr)
            if not args.skip_preflight:
                return 1

    cfg = BenchmarkConfig(
        top_k=int(env("TOP_K", "5")),
        qdrant_url=env("QDRANT_RAG_URL", "http://localhost:8000"),
        collection=env("QDRANT_RAG_COLLECTION", "istu_eval"),
        owui_url=env("OPENWEBUI_URL", ""),
        owui_session=owui_session,
        owui_kb=env("OPENWEBUI_KB_ID", ""),
        skip_openwebui=args.skip_openwebui,
        retrieval_only=args.retrieval_only,
    )

    write_json(run_dir / "golden_qa_hash.json", {"sha256": file_hash(golden_path), "count": len(rows)})

    if not args.skip_preflight:
        preflight_errors = validate_connectivity(cfg)
        if preflight_errors:
            for err in preflight_errors:
                print(f"Preflight FAIL: {err}", file=sys.stderr)
            print(
                "\nИсправьте benchmark.env и повторите. "
                "Только qdrant_rag: --skip-openwebui",
                file=sys.stderr,
            )
            return 1

    concurrency = max(1, args.concurrency)
    print(
        f"Вопросов: {len(rows)} | concurrency: {concurrency} | "
        f"qdrant={cfg.qdrant_url} | owui={'off' if cfg.skip_openwebui else cfg.owui_url}",
        flush=True,
    )

    results_by_index: dict[int, dict] = {}
    done = 0
    failed = 0
    save_lock = threading.Lock()
    out_path = run_dir / "benchmark_results.jsonl"
    print(f"Сохранение: {out_path}", flush=True)
    print("Первый ответ может занять 1–3 мин (RAG + LLM)…", flush=True)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(process_row, i, row, cfg, len(rows)): i
            for i, row in enumerate(rows, start=1)
        }
        for future in as_completed(futures):
            idx = futures[future]
            done += 1
            try:
                result_index, entry = future.result()
                results_by_index[result_index] = entry
                with save_lock:
                    ordered = [results_by_index[i] for i in sorted(results_by_index)]
                    write_jsonl(out_path, ordered)
            except Exception as exc:
                failed += 1
                print(f"[{done}/{len(rows)}] idx={idx} ОШИБКА: {exc}", file=sys.stderr, flush=True)

    print(f"\nРезультаты: {out_path} | ошибок: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
