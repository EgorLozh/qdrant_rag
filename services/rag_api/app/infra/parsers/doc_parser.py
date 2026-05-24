import os
import shutil
import subprocess
from pathlib import Path

# Русские .doc (ISTU и др.) — antiword с -m cp1251.txt выдаёт байты Windows-1251
_DEFAULT_MAPPING = "cp1251.txt"
_UTF8_MAPPING = "UTF-8.txt"
_CP1251_ENCODING = "cp1251"


def _mapping_dir() -> Path:
    return Path(os.environ.get("ANTIWORD_MAP_DIR", "/usr/share/antiword"))


def _mapping_path(name: str = _DEFAULT_MAPPING) -> Path:
    return _mapping_dir() / name


def _standard_mapping_dirs() -> tuple[Path, Path]:
    return Path("/usr/share/antiword"), Path.home() / ".antiword"


def _install_mapping_for_antiword() -> None:
    """antiword ищет файлы только в ~/.antiword и /usr/share/antiword."""
    src_dir = _mapping_dir().resolve()
    if src_dir in {d.resolve() for d in _standard_mapping_dirs()}:
        return

    dest_dir = Path.home() / ".antiword"
    dest_dir.mkdir(parents=True, exist_ok=True)
    src = _mapping_path()
    dest = dest_dir / _DEFAULT_MAPPING
    if not src.is_file():
        return
    if not dest.is_file() or src.stat().st_mtime > dest.stat().st_mtime:
        shutil.copy2(src, dest)


def _decode_stderr(raw: bytes) -> str:
    if not raw:
        return ""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode(_CP1251_ENCODING, errors="replace")


def _cyrillic_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    cyrillic = sum(1 for c in letters if "\u0400" <= c <= "\u04FF")
    return cyrillic / len(letters)


def _looks_broken(text: str) -> bool:
    if not text.strip():
        return False
    if "\ufffd" in text:
        return True
    return _cyrillic_ratio(text) < 0.05


def _run_antiword(antiword: str, path: str, mapping: str) -> tuple[int, bytes, bytes]:
    # antiword ищет mapping только по имени в ~/.antiword и /usr/share/antiword
    cmd = [antiword, "-m", mapping, path]
    result = subprocess.run(cmd, capture_output=True, check=False)
    return result.returncode, result.stdout, result.stderr


def parse_doc(path: str) -> str:
    antiword = shutil.which("antiword")
    if antiword is None:
        raise RuntimeError(
            "antiword is not installed; required for .doc files "
            "(apt: antiword, or rebuild the Docker image)"
        )

    mapping = _mapping_path()
    if not mapping.is_file():
        raise RuntimeError(
            f"antiword mapping file missing: {mapping}. "
            "Install antiword (apt) or set ANTIWORD_MAP_DIR."
        )

    _install_mapping_for_antiword()

    code, stdout, stderr = _run_antiword(antiword, path, _DEFAULT_MAPPING)
    if code != 0:
        err = _decode_stderr(stderr).strip()
        raise ValueError(err or f"antiword failed with code {code}")

    try:
        text = stdout.decode(_CP1251_ENCODING).strip()
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"antiword output is not valid {_CP1251_ENCODING}: {exc}"
        ) from exc

    utf8_mapping = _mapping_path(_UTF8_MAPPING)
    if _looks_broken(text) and utf8_mapping.is_file():
        code2, stdout2, _ = _run_antiword(antiword, path, _UTF8_MAPPING)
        if code2 == 0 and stdout2:
            try:
                text_utf8 = stdout2.decode("utf-8").strip()
            except UnicodeDecodeError:
                pass
            else:
                if not _looks_broken(text_utf8) and _cyrillic_ratio(text_utf8) >= _cyrillic_ratio(
                    text
                ):
                    return text_utf8

    return text
