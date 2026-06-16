#!/usr/bin/env python3
"""Инвентаризация корпуса ИЖГТУ: парсинг документов и manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts.config import REPO_ROOT, corpus_dir, corpus_manifest_path

SUPPORTED_SUFFIXES = {".pdf", ".doc", ".docx", ".txt", ".md", ".markdown"}

_RAG_API_ROOT = REPO_ROOT / "services" / "rag_api"
if _RAG_API_ROOT.is_dir() and str(_RAG_API_ROOT) not in sys.path:
    sys.path.insert(0, str(_RAG_API_ROOT))

# antiword mapping из репозитория (локальный dev на Linux)
_ANTIWORD_MAP = REPO_ROOT / "antiword" / "cp1251.txt"
if _ANTIWORD_MAP.is_file():
    os.environ.setdefault("ANTIWORD_MAP_DIR", str(REPO_ROOT / "antiword"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory_local(source_dir: Path) -> dict:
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

    parsed_via = "local"
    if errors and all(e["filename"].endswith(".doc") for e in errors):
        parsed_via = "local (antiword missing for .doc — use --docker on Windows)"

    return {
        "source_dir": str(source_dir),
        "file_count": len(paths),
        "parsed_ok": sum(1 for f in files if f.get("parse_ok")),
        "parse_errors": len(errors),
        "total_chars": sum(f.get("char_count", 0) for f in files),
        "files": files,
        "errors": errors,
        "parsed_via": parsed_via,
    }


def inventory_docker(source_dir: Path, output: Path) -> dict:
    """Парсинг через одноразовый контейнер (rag-api может быть остановлен)."""
    runner = Path(__file__).resolve().parent / "inventory_runner.py"
    out_dir = output.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "docker",
        "compose",
        "run",
        "--rm",
        "--no-deps",
        "-v",
        f"{source_dir.resolve()}:/corpus:ro",
        "-v",
        f"{runner.resolve()}:/tmp/inventory_runner.py:ro",
        "-v",
        f"{out_dir.resolve()}:/out",
        "rag-api",
        "python",
        "/tmp/inventory_runner.py",
        "--source",
        "/corpus",
        "--out-dir",
        "/out",
    ]
    print("Запуск:", " ".join(cmd[-8:]), file=sys.stderr)
    result = subprocess.run(cmd, cwd=REPO_ROOT, check=False, capture_output=True, text=True)
    if result.stdout.strip():
        print(result.stdout.strip())
    if not output.exists():
        err = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(
            "docker compose run не создал corpus_manifest.json.\n"
            "Проверьте: Docker Desktop запущен, в корне репо есть .env "
            "(EMBEDDING_BASE_URL, OLLAMA_BASE_URL).\n"
            f"{err}"
        )
    if result.returncode != 0:
        print(result.stderr.strip(), file=sys.stderr)

    return json.loads(output.read_text(encoding="utf-8"))


def write_outputs(manifest: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_light = {k: v for k, v in manifest.items() if k != "files"}
    manifest_light["files"] = manifest.get("files", [])
    if manifest.get("files") and "text" in manifest["files"][0]:
        manifest_light["files"] = [
            {key: val for key, val in f.items() if key != "text"} for f in manifest["files"]
        ]
    output.write_text(json.dumps(manifest_light, ensure_ascii=False, indent=2), encoding="utf-8")

    texts_path = output.parent / "corpus_texts.json"
    if manifest.get("files") and "text" in (manifest["files"][0] if manifest["files"] else {}):
        texts = {f["filename"]: f["text"] for f in manifest["files"] if f.get("text")}
        texts_path.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    elif not texts_path.exists():
        texts_path.write_text("{}", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Инвентаризация корпуса ИЖГТУ")
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--docker",
        action="store_true",
        help="Парсинг в контейнере rag-api (рекомендуется на Windows для .doc)",
    )
    args = parser.parse_args()

    source = args.source or corpus_dir()
    output = args.output or corpus_manifest_path()

    if not source.is_dir():
        print(f"Каталог не найден: {source}", file=sys.stderr)
        return 1

    try:
        if args.docker:
            manifest_light = inventory_docker(source, output)
            parse_errors = manifest_light.get("parse_errors", 0)
            parsed_ok = manifest_light.get("parsed_ok", 0)
            file_count = manifest_light.get("file_count", 0)
        else:
            manifest = inventory_local(source)
            write_outputs(manifest, output)
            parse_errors = manifest["parse_errors"]
            parsed_ok = manifest["parsed_ok"]
            file_count = manifest["file_count"]
            if parse_errors:
                doc_errors = sum(1 for e in manifest["errors"] if e["filename"].endswith(".doc"))
                if doc_errors:
                    print(
                        f"\nПодсказка: {doc_errors} файлов .doc не распарсились без antiword.\n"
                        "  python -m scripts.inventory_corpus --docker\n",
                        file=sys.stderr,
                    )
    except Exception as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    texts_path = output.parent / "corpus_texts.json"
    print(f"Manifest: {output}")
    print(f"Texts:    {texts_path}")
    print(f"Файлов: {file_count}, успешно: {parsed_ok}, ошибок: {parse_errors}")
    return 0 if parse_errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
