"""Detect real file format by magic bytes (extension may lie)."""


def sniff_format(path: str) -> str:
    with open(path, "rb") as f:
        header = f.read(512)

    if header.startswith(b"PK\x03\x04"):
        return "docx"
    if header.startswith(b"%PDF"):
        return "pdf"
    stripped = header.lstrip()
    if stripped.startswith(b"<") or stripped.lower().startswith(b"<!doctype"):
        return "html"
    if header.startswith(b"{\\rtf"):
        return "rtf"
    return "ole_doc"
