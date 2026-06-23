"""Реестр RAG-систем в бенчмарке."""

from __future__ import annotations

BENCHMARK_SYSTEMS = ("qdrant_rag", "openwebui", "cursor_cli_rag", "grigory_istu_rag")

SYSTEM_LABELS = {
    "qdrant_rag": "qdrant_rag",
    "openwebui": "OpenWebUI",
    "cursor_cli_rag": "Cursor CLI RAG",
    "grigory_istu_rag": "grigory_istu_rag",
}

# Короткие имена для логов run_benchmark
SYSTEM_LOG_NAMES = {
    "qdrant_rag": "qdrant",
    "openwebui": "openwebui",
    "cursor_cli_rag": "cursor_cli",
    "grigory_istu_rag": "grigory",
}
