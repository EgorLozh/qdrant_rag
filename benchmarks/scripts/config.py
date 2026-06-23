from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BENCHMARKS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCHMARKS_ROOT.parent
ISTU_DIR = BENCHMARKS_ROOT / "istu"
RESULTS_DIR = ISTU_DIR / "results"

load_dotenv(ISTU_DIR / "benchmark.env")
load_dotenv(REPO_ROOT / ".env")


def env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def timeout_seconds(key: str, default: float) -> float:
    raw = env(key, "").strip()
    if not raw:
        return default
    return float(raw)


def openwebui_timeout(default: float = 600) -> float:
    return timeout_seconds("OPENWEBUI_TIMEOUT", default)


def qdrant_rag_timeout(default: float = 600) -> float:
    return timeout_seconds("QDRANT_RAG_TIMEOUT", default)


def cursor_cli_rag_timeout(default: float = 600) -> float:
    return timeout_seconds("CURSOR_CLI_RAG_TIMEOUT", default)


def grigory_istu_rag_timeout(default: float = 600) -> float:
    return timeout_seconds("GRIGORY_ISTU_RAG_TIMEOUT", default)


def require_env(key: str) -> str:
    value = os.environ.get(key, "").strip()
    if not value:
        raise RuntimeError(f"Переменная окружения {key} не задана")
    return value


def corpus_dir() -> Path:
    raw = env("CORPUS_DIR", "documents/istu_docx_corpus/files")
    path = Path(raw)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def golden_qa_path() -> Path:
    return ISTU_DIR / "golden_qa.jsonl"


def golden_qa_candidates_path() -> Path:
    return ISTU_DIR / "golden_qa_candidates.jsonl"


def corpus_manifest_path() -> Path:
    return ISTU_DIR / "corpus_manifest.json"


def config_snapshot_dir() -> Path:
    path = ISTU_DIR / "config_snapshot"
    path.mkdir(parents=True, exist_ok=True)
    return path


def new_run_dir(run_id: str | None = None) -> Path:
    from datetime import datetime, timezone

    rid = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / rid
    path.mkdir(parents=True, exist_ok=True)
    return path
