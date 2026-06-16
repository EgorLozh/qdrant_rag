#!/usr/bin/env python3
"""Smoke-test OpenWebUI: auth, лёгкие API и один chat completion."""

from __future__ import annotations

import argparse
import json
import sys
import time

import httpx

from scripts.config import env, openwebui_timeout
from scripts.openwebui_auth import (
    OpenWebUIAuthError,
    build_openwebui_session,
    create_openwebui_client,
    validate_openwebui_session,
)


def _ping(client: httpx.Client, base_url: str, path: str, headers: dict | None = None) -> tuple[int, float]:
    t0 = time.perf_counter()
    resp = client.get(f"{base_url}{path}", headers=headers or {})
    return resp.status_code, (time.perf_counter() - t0) * 1000


def chat_completion(
    *,
    base_url: str,
    session,
    question: str,
    kb_id: str | None,
    model: str,
    timeout: float,
) -> tuple[int, dict, float]:
    base_url = base_url.rstrip("/")
    headers = session.auth_headers()
    body: dict = {
        "messages": [{"role": "user", "content": question}],
        "stream": False,
    }
    if model:
        body["model"] = model
    if kb_id:
        body["files"] = [{"type": "collection", "id": kb_id}]

    t0 = time.perf_counter()
    with create_openwebui_client(session, timeout=timeout) as client:
        resp = client.post(
            f"{base_url}/api/chat/completions",
            json=body,
            headers=headers,
            timeout=timeout,
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    try:
        payload = resp.json()
    except json.JSONDecodeError:
        payload = {"raw_text": resp.text[:2000]}
    return resp.status_code, payload, elapsed_ms


def extract_answer(payload: dict) -> str:
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        return choices[0].get("message", {}).get("content", "") or ""
    return payload.get("content") or payload.get("message", "") or ""


def run_step(label: str, fn) -> bool:
    print(f"\n--- {label} ---", flush=True)
    try:
        ok, detail = fn()
    except httpx.HTTPError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return False
    status = "OK" if ok else "FAIL"
    print(f"{status}: {detail}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test OpenWebUI")
    parser.add_argument(
        "--question",
        default="Hi",
        help="Вопрос для chat (короткий — быстрее)",
    )
    parser.add_argument(
        "--with-rag",
        action="store_true",
        help="Также проверить chat с Knowledge Base (медленнее, часто 504 на nginx)",
    )
    parser.add_argument(
        "--rag-question",
        default="Какой университет?",
        help="Вопрос для RAG-проверки",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=openwebui_timeout(),
        help="Таймаут chat, сек",
    )
    args = parser.parse_args()

    base_url = env("OPENWEBUI_URL", "").strip().rstrip("/")
    if not base_url:
        print("OPENWEBUI_URL не задан", file=sys.stderr)
        return 1

    kb_id = env("OPENWEBUI_KB_ID", "").strip() or None
    model = env("OPENWEBUI_MODEL", "").strip()

    print(f"URL:   {base_url}")
    print(f"Model: {model or '(default)'}")
    print(f"KB:    {kb_id or '—'}")

    try:
        session = build_openwebui_session()
        validate_openwebui_session(base_url, session)
    except OpenWebUIAuthError as exc:
        print(f"\nAuth FAIL: {exc}", file=sys.stderr)
        return 1

    results: list[bool] = []

    def step_auth():
        return True, "Basic Auth + API key"

    def step_health():
        with create_openwebui_client(session, timeout=30) as client:
            code, ms = _ping(client, base_url, "/health")
        return code == 200, f"/health -> HTTP {code} ({ms:.0f} ms)"

    def step_models():
        with create_openwebui_client(session, timeout=30) as client:
            code, ms = _ping(client, base_url, "/api/v1/models", session.auth_headers())
        return code == 200, f"/api/v1/models -> HTTP {code} ({ms:.0f} ms)"

    def step_chat_no_rag():
        code, payload, ms = chat_completion(
            base_url=base_url,
            session=session,
            question=args.question,
            kb_id=None,
            model=model,
            timeout=args.timeout,
        )
        if code >= 400:
            return False, f"HTTP {code} ({ms:.0f} ms) — {payload.get('raw_text', payload)[:120]}"
        answer = extract_answer(payload)
        preview = answer.replace("\n", " ")[:120]
        return True, f"HTTP {code} ({ms:.0f} ms) — {preview!r}"

    def step_chat_rag():
        if not kb_id:
            return False, "OPENWEBUI_KB_ID не задан"
        code, payload, ms = chat_completion(
            base_url=base_url,
            session=session,
            question=args.rag_question,
            kb_id=kb_id,
            model=model,
            timeout=args.timeout,
        )
        if code >= 400:
            hint = ""
            if code == 504:
                hint = " (nginx ~60s — увеличьте proxy_read_timeout)"
            return False, f"HTTP {code} ({ms:.0f} ms){hint}"
        answer = extract_answer(payload)
        preview = answer.replace("\n", " ")[:120]
        return True, f"HTTP {code} ({ms:.0f} ms) — {preview!r}"

    results.append(run_step("1. Auth", step_auth))
    results.append(run_step("2. Health", step_health))
    results.append(run_step("3. Models API", step_models))
    results.append(run_step("4. Chat (без RAG)", step_chat_no_rag))
    if args.with_rag:
        results.append(run_step("5. Chat (с Knowledge Base)", step_chat_rag))

    passed = sum(results)
    total = len(results)
    print(f"\n=== Итого: {passed}/{total} ===")

    if passed == total:
        print("OpenWebUI доступен и отвечает.")
        return 0

    if results[3]:  # chat without RAG ok
        print(
            "\nДостучаться можно: auth и chat без RAG работают. "
            "RAG-бенчмарк упирается в nginx timeout (~60s) — нужен proxy_read_timeout на сервере.",
            file=sys.stderr,
        )
        return 0 if not args.with_rag else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
