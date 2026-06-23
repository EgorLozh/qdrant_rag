"""HTTP-клиент Cursor CLI RAG (POST /query)."""

from __future__ import annotations

import time

import httpx

from scripts.config import cursor_cli_rag_timeout


def query_cursor_cli_rag(
    client: httpx.Client, base_url: str, question: str
) -> dict:
    base_url = base_url.rstrip("/")
    t0 = time.perf_counter()
    resp = client.post(
        f"{base_url}/query",
        json={"question": question},
        timeout=cursor_cli_rag_timeout(),
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    resp.raise_for_status()
    data = resp.json()
    sources = [
        {"source_filename": s.get("source_filename", "")}
        for s in data.get("sources", [])
        if isinstance(s, dict)
    ]
    return {
        "answer": data.get("answer", ""),
        "sources": sources,
        "latency_ms": round(latency_ms, 1),
        "status": "ok",
    }


def validate_cursor_cli_rag(base_url: str, *, client: httpx.Client | None = None) -> None:
    base_url = base_url.rstrip("/")
    if client is not None:
        resp = client.get(f"{base_url}/health", timeout=15)
        if resp.status_code != 200:
            raise RuntimeError(f"cursor_cli_rag /health → HTTP {resp.status_code}")
        return
    with httpx.Client(timeout=15) as c:
        validate_cursor_cli_rag(base_url, client=c)
