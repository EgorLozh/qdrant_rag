from __future__ import annotations

import re
from typing import Any


def normalize(text: str) -> str:
    text = text.lower().strip()
    return re.sub(r"\s+", " ", text)


def _source_filename(source: dict[str, Any]) -> str:
    return source.get("source_filename") or source.get("source_file", "")


def source_file_hit(sources: list[dict[str, Any]], expected_files: list[str]) -> bool:
    retrieved = {_source_filename(s) for s in sources}
    return any(f in retrieved for f in expected_files)


def evidence_in_sources(sources: list[dict[str, Any]], evidence_spans: list[str]) -> bool:
    if not evidence_spans:
        return False
    combined = " ".join(
        normalize(s.get("text_preview") or s.get("text") or "") for s in sources
    )
    for span in evidence_spans:
        snippet = normalize(span)
        if snippet and snippet[:40] in combined:
            return True
        if snippet and snippet in combined:
            return True
    return False


def reciprocal_rank(sources: list[dict[str, Any]], expected_files: list[str]) -> float:
    for i, source in enumerate(sources, start=1):
        if _source_filename(source) in expected_files:
            return 1.0 / i
    return 0.0


def compute_retrieval_metrics(
    rows: list[dict[str, Any]], *, system_key: str
) -> dict[str, float]:
    if not rows:
        return {"hit_at_k": 0.0, "mrr": 0.0, "evidence_recall": 0.0, "count": 0}

    hits = 0
    mrr_sum = 0.0
    evidence_hits = 0
    answerable = 0

    for row in rows:
        if not row.get("answerable", True):
            continue
        answerable += 1
        sources = row.get(system_key, {}).get("sources") or []
        expected_files = row.get("source_files") or []
        spans = row.get("evidence_spans") or []

        if source_file_hit(sources, expected_files):
            hits += 1
        mrr_sum += reciprocal_rank(sources, expected_files)
        if evidence_in_sources(sources, spans):
            evidence_hits += 1

    n = max(answerable, 1)
    return {
        "hit_at_k": hits / n,
        "mrr": mrr_sum / n,
        "evidence_recall": evidence_hits / n,
        "count": answerable,
    }
