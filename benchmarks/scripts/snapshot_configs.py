#!/usr/bin/env python3
"""Snapshot конфигураций qdrant_rag и OpenWebUI."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

from scripts.config import config_snapshot_dir, env
from scripts.cursor_cli_rag import validate_cursor_cli_rag
from scripts.io_utils import write_json
from scripts.openwebui_auth import (
    OpenWebUIAuthError,
    build_openwebui_session,
    create_openwebui_client,
    validate_openwebui_session,
)


def snapshot_qdrant_rag(client: httpx.Client, base_url: str, collection: str) -> dict:
    base_url = base_url.rstrip("/")
    data: dict = {"url": base_url, "captured_at": datetime.now(timezone.utc).isoformat()}

    health = client.get(f"{base_url}/health", timeout=15)
    health.raise_for_status()
    data["health"] = health.json()

    collections = client.get(f"{base_url}/collections", timeout=15)
    collections.raise_for_status()
    data["collections"] = collections.json()

    try:
        stats = client.get(f"{base_url}/collections/{collection}/stats", timeout=15)
        if stats.status_code == 200:
            data["collection_stats"] = stats.json()
    except httpx.HTTPError:
        data["collection_stats"] = None

    return data


def snapshot_openwebui(base_url: str, session, kb_id: str) -> dict:
    base_url = base_url.rstrip("/")
    data: dict = {
        "url": base_url,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "basic_auth": session.basic_auth is not None,
        "api_key": True,
    }

    with create_openwebui_client(session, timeout=15) as client:
        try:
            health = client.get(f"{base_url}/health")
            data["health_status"] = health.status_code
        except httpx.HTTPError as exc:
            data["health_error"] = str(exc)

        headers = session.auth_headers()
        for path in (
            "/api/v1/knowledge/",
            f"/api/v1/knowledge/{kb_id}" if kb_id else None,
            "/api/v1/retrieval/embedding",
        ):
            if not path:
                continue
            try:
                resp = client.get(f"{base_url}{path}", headers=headers)
                data[path] = resp.json() if resp.status_code == 200 else {"status": resp.status_code}
            except httpx.HTTPError as exc:
                data[path] = {"error": str(exc)}

    data["kb_id"] = kb_id
    return data


def snapshot_cursor_cli_rag(client: httpx.Client, base_url: str) -> dict:
    base_url = base_url.rstrip("/")
    data: dict = {
        "url": base_url,
        "captured_at": datetime.now(timezone.utc).isoformat(),
    }
    health = client.get(f"{base_url}/health", timeout=15)
    health.raise_for_status()
    data["health"] = health.json()
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description="Snapshot конфигураций RAG-систем")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    output_dir = args.output_dir or config_snapshot_dir()
    qdrant_url = env("QDRANT_RAG_URL", "http://localhost:8000")
    collection = env("QDRANT_RAG_COLLECTION", "istu_eval")
    owui_url = env("OPENWEBUI_URL", "")
    owui_kb = env("OPENWEBUI_KB_ID", "")
    cursor_cli_url = env("CURSOR_CLI_RAG_URL", "")

    with httpx.Client() as client:
        try:
            qdrant_snap = snapshot_qdrant_rag(client, qdrant_url, collection)
            write_json(output_dir / "qdrant_rag.json", qdrant_snap)
            print(f"qdrant_rag: {output_dir / 'qdrant_rag.json'}")
        except httpx.HTTPError as exc:
            print(f"qdrant_rag недоступен: {exc}", file=sys.stderr)

        if owui_url:
            try:
                session = build_openwebui_session()
                validate_openwebui_session(owui_url, session)
                owui_snap = snapshot_openwebui(owui_url, session, owui_kb)
                write_json(output_dir / "openwebui.json", owui_snap)
                print(f"openwebui: {output_dir / 'openwebui.json'}")
            except OpenWebUIAuthError as exc:
                print(f"openwebui auth: {exc}", file=sys.stderr)
                return 1
        else:
            print("OPENWEBUI_URL не задан — пропуск", file=sys.stderr)

        if cursor_cli_url:
            try:
                snap = snapshot_cursor_cli_rag(client, cursor_cli_url)
                write_json(output_dir / "cursor_cli_rag.json", snap)
                print(f"cursor_cli_rag: {output_dir / 'cursor_cli_rag.json'}")
            except (httpx.HTTPError, RuntimeError) as exc:
                print(f"cursor_cli_rag недоступен: {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
