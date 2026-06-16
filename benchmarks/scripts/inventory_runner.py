#!/usr/bin/env python3
"""Запуск inventory внутри контейнера rag-api (antiword + cp1251)."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SUPPORTED_SUFFIXES = {".pdf", ".doc", ".docx", ".txt", ".md", ".markdown"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(source_dir: Path) -> dict:
    from app.infra.parsers import CompositeDocumentParser

    parser = CompositeDocumentParser()
    files: list[dict] = []
    errors: list[dict] = []

    paths = sorted(
        p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )

    for path in paths:
        entry = {
            "filename": path.name,
            "suffix": path.suffix.lower(),
            "size_bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        try:
            text = parser.parse(str(path), path.name)
            entry["char_count"] = len(text)
            entry["word_count"] = len(text.split())
            entry["parse_ok"] = bool(text.strip())
            entry["text"] = text
            files.append(entry)
        except Exception as exc:
            errors.append({"filename": path.name, "error": str(exc)})

    return {
        "source_dir": str(source_dir),
        "file_count": len(paths),
        "parsed_ok": sum(1 for f in files if f.get("parse_ok")),
        "parse_errors": len(errors),
        "total_chars": sum(f.get("char_count", 0) for f in files),
        "files": files,
        "errors": errors,
        "parsed_via": "docker/rag-api",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    manifest = inventory(args.source)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest_light = {k: v for k, v in manifest.items() if k != "files"}
    manifest_light["files"] = [
        {key: val for key, val in f.items() if key != "text"} for f in manifest["files"]
    ]
    (args.out_dir / "corpus_manifest.json").write_text(
        json.dumps(manifest_light, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    texts = {f["filename"]: f["text"] for f in manifest["files"] if f.get("text")}
    (args.out_dir / "corpus_texts.json").write_text(
        json.dumps(texts, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"file_count={manifest['file_count']} "
        f"parsed_ok={manifest['parsed_ok']} "
        f"parse_errors={manifest['parse_errors']}"
    )
    return 0 if manifest["parse_errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
