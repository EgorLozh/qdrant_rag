from html.parser import HTMLParser


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if text:
            self._parts.append(text)

    def get_text(self) -> str:
        return "\n".join(self._parts)


def parse_html(path: str) -> str:
    raw = open(path, encoding="utf-8", errors="replace").read()
    parser = _TextExtractor()
    parser.feed(raw)
    return parser.get_text()
