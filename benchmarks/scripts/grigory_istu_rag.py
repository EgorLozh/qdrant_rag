"""HTTP-клиент grigory_istu_rag (POST /query, Bearer auth, display_block)."""

from __future__ import annotations

import time

import httpx

from scripts.config import grigory_istu_rag_timeout


def _normalize_sources(sources: list) -> list[dict]:
    result: list[dict] = []
    for item in sources:
        if not isinstance(item, dict):
            continue
        filename = item.get("source_filename") or item.get("source_file", "")
        result.append({"source_filename": filename})
    return result


def query_grigory_istu_rag(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    question: str,
) -> dict:
    base_url = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"}
    t0 = time.perf_counter()
    resp = client.post(
        f"{base_url}/query",
        json={"question": question, "include_raw_context": False},
        headers=headers,
        timeout=grigory_istu_rag_timeout(),
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    resp.raise_for_status()
    data = resp.json()
    answer = data.get("display_block") or data.get("answer", "")
    return {
        "answer": answer,
        "sources": _normalize_sources(data.get("sources", [])),
        "latency_ms": round(latency_ms, 1),
        "status": "ok",
    }


def validate_grigory_istu_rag(
    base_url: str,
    api_key: str,
    *,
    client: httpx.Client | None = None,
) -> None:
    base_url = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"}
    if client is not None:
        resp = client.get(f"{base_url}/health", headers=headers, timeout=15)
        if resp.status_code != 200:
            raise RuntimeError(f"grigory_istu_rag /health → HTTP {resp.status_code}")
        return
    with httpx.Client(timeout=15) as c:
        validate_grigory_istu_rag(base_url, api_key, client=c)
