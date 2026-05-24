import re


def parse_rtf(path: str) -> str:
    raw = open(path, encoding="utf-8", errors="replace").read()
    # crude strip — enough for indexing; not a full RTF renderer
    text = re.sub(r"\\[a-z]+\d* ?", " ", raw)
    text = re.sub(r"[{}\\]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
