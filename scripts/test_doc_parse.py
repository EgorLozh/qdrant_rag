#!/usr/bin/env python3
"""
Smoke-test парсинга .doc (antiword + cp1251 mapping).

На Windows antiword обычно не установлен — используйте --docker.

Примеры:
  python scripts/test_doc_parse.py --check-only
  python scripts/test_doc_parse.py --docker --check-only
  python scripts/test_doc_parse.py --docker documents/.../file.doc
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Callable

SUPPORTED = {".doc", ".docx"}
CONTAINER_APP = Path("/app")
CONTAINER_PARSERS = CONTAINER_APP / "app" / "infra" / "parsers"
CONTAINER_MAPPING = Path("/usr/share/antiword/cp1251.txt")


def _host_repo_root() -> Path | None:
    script = Path(__file__).resolve()
    if script.parent.name != "scripts":
        return None
    root = script.parents[1]
    if (root / "services" / "rag_api").is_dir():
        return root
    return None


def _host_parsers_dir() -> Path | None:
    root = _host_repo_root()
    if root is None:
        return None
    parsers = root / "services" / "rag_api" / "app" / "infra" / "parsers"
    return parsers if (parsers / "doc_parser.py").is_file() else None


def _in_rag_api_container() -> bool:
    return (CONTAINER_PARSERS / "doc_parser.py").is_file()


def _load_parser_module(name: str, parsers_dir: Path) -> ModuleType:
    path = parsers_dir / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _import_parsers() -> tuple[Callable, Callable, Callable]:
    """parse_doc, parse_docx, sniff_format."""
    if _in_rag_api_container():
        if str(CONTAINER_APP) not in sys.path:
            sys.path.insert(0, str(CONTAINER_APP))
        from app.infra.parsers.doc_parser import parse_doc
        from app.infra.parsers.docx_parser import parse_docx
        from app.infra.parsers.sniff import sniff_format

        return parse_doc, parse_docx, sniff_format

    parsers_dir = _host_parsers_dir()
    if parsers_dir is None:
        raise RuntimeError(
            "не найден каталог parsers: запустите из репозитория или в контейнере rag-api"
        )

    root = _host_repo_root()
    if root and (root / "antiword" / "cp1251.txt").is_file():
        os.environ.setdefault("ANTIWORD_MAP_DIR", str(root / "antiword"))

    doc_parser = _load_parser_module("doc_parser", parsers_dir)
    sniff = _load_parser_module("sniff", parsers_dir)
    docx_parser = _load_parser_module("docx_parser", parsers_dir)
    return doc_parser.parse_doc, docx_parser.parse_docx, sniff.sniff_format


def _print_docker_hint() -> None:
    print(
        "\nПодсказка (Windows / без antiword):\n"
        "  python scripts/test_doc_parse.py --docker --check-only\n"
        "  python scripts/test_doc_parse.py --docker path\\to\\file.doc\n"
    )


def check_environment(*, require_antiword: bool) -> list[str]:
    errors: list[str] = []

    repo_map = _host_repo_root()
    if repo_map and (repo_map / "antiword" / "cp1251.txt").is_file():
        p = repo_map / "antiword" / "cp1251.txt"
        print(f"OK  mapping в репо: {p} ({p.stat().st_size} bytes)")
    elif _in_rag_api_container() and CONTAINER_MAPPING.is_file():
        print(f"OK  mapping в контейнере: {CONTAINER_MAPPING}")
    elif not _in_rag_api_container():
        errors.append("нет antiword/cp1251.txt в репо (папка antiword/)")

    runtime_map = Path(os.environ.get("ANTIWORD_MAP_DIR", "/usr/share/antiword")) / "cp1251.txt"
    if runtime_map.is_file():
        print(f"OK  mapping runtime: {runtime_map}")
    elif not _in_rag_api_container():
        print(f"WARN mapping runtime: {runtime_map}")

    antiword = shutil.which("antiword")
    if antiword is None:
        msg = "antiword не в PATH — на Windows используйте --docker"
        if require_antiword:
            errors.append(msg)
        else:
            print(f"WARN {msg}")
    else:
        print(f"OK  antiword: {antiword}")

    return errors


def parse_file(
    path: Path,
    preview: int,
    parse_doc: Callable,
    parse_docx: Callable,
    sniff_format: Callable,
) -> None:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise SystemExit(f"ожидается .doc или .docx, получено: {suffix}")
    if not path.is_file():
        raise SystemExit(f"файл не найден: {path}")

    print(f"OK  файл: {path} ({path.stat().st_size} bytes)")

    if suffix == ".doc":
        print(f"    sniff: {sniff_format(str(path))}")
        text = parse_doc(str(path))
    else:
        print("    sniff: docx (zip)")
        text = parse_docx(str(path))

    print(f"OK  извлечено символов: {len(text)}")
    if text:
        snippet = text[:preview]
        mark = "…" if len(text) > preview else ""
        print(f"--- preview ({min(len(text), preview)} chars) ---")
        print(snippet + mark)
    else:
        print("WARN  текст пустой после парсинга")


def run_in_docker(file: Path | None, check_only: bool, preview: int) -> int:
    root = _host_repo_root()
    if root is None:
        print("FAIL запуск --docker возможен только из корня репозитория (scripts/...)")
        return 1

    script_src = root / "scripts" / "test_doc_parse.py"
    script_dst = "/tmp/test_doc_parse.py"

    def compose(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["docker", "compose", *args],
            cwd=root,
            check=False,
        )

    if compose("cp", str(script_src), f"rag-api:{script_dst}").returncode != 0:
        print("FAIL не удалось скопировать скрипт (docker compose up?)")
        return 1

    exec_args: list[str] = ["exec", "-T", "rag-api", "python", script_dst]
    if file is not None:
        dest = f"/tmp/{file.name}"
        if compose("cp", str(file.resolve()), f"rag-api:{dest}").returncode != 0:
            print(f"FAIL не удалось скопировать {file}")
            return 1
        exec_args.extend([dest, "--preview", str(preview)])
    else:
        exec_args.append("--check-only")

    print("=== docker compose exec ===")
    print(" ", " ".join(exec_args))
    return compose(*exec_args).returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="Проверка парсинга .doc (antiword + cp1251)")
    ap.add_argument("file", nargs="?", type=Path, help="Путь к .doc или .docx")
    ap.add_argument("--check-only", action="store_true", help="Только окружение")
    ap.add_argument("--preview", type=int, default=400, help="Длина превью текста")
    ap.add_argument(
        "--docker",
        action="store_true",
        help="Запуск внутри контейнера rag-api (рекомендуется на Windows)",
    )
    args = ap.parse_args()

    if args.docker:
        return run_in_docker(args.file, args.check_only, args.preview)

    try:
        parse_doc, parse_docx, sniff_format = _import_parsers()
    except RuntimeError as exc:
        print(f"FAIL {exc}")
        return 1

    print("=== environment ===")
    errors = check_environment(require_antiword=args.file is not None)
    if errors:
        for err in errors:
            print(f"FAIL {err}")
        _print_docker_hint()
        return 1

    if args.check_only and args.file is None:
        print("\nПроверки пройдены.")
        return 0

    if args.file is None:
        ap.error("укажите file, --check-only или --docker")

    try:
        print("\n=== parse ===")
        parse_file(args.file.resolve(), args.preview, parse_doc, parse_docx, sniff_format)
    except Exception as exc:
        print(f"\nFAIL {exc}")
        _print_docker_hint()
        return 1

    print("\nГотово.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
