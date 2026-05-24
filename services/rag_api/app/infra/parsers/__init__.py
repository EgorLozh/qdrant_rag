import logging
from pathlib import Path

from app.core.ports import DocumentParserPort
from app.infra.parsers.doc_parser import parse_doc
from app.infra.parsers.docx_parser import parse_docx
from app.infra.parsers.html_parser import parse_html
from app.infra.parsers.pdf_parser import parse_pdf
from app.infra.parsers.rtf_parser import parse_rtf
from app.infra.parsers.sniff import sniff_format
from app.infra.parsers.text_parser import parse_text

logger = logging.getLogger(__name__)

_SUPPORTED = {".pdf", ".doc", ".docx", ".txt", ".md", ".markdown"}


class CompositeDocumentParser(DocumentParserPort):
    def supports(self, filename: str) -> bool:
        return Path(filename).suffix.lower() in _SUPPORTED

    def parse(self, path: str, filename: str) -> str:
        suffix = Path(filename).suffix.lower()
        if suffix == ".pdf":
            return parse_pdf(path)
        if suffix == ".docx":
            return parse_docx(path)
        if suffix == ".doc":
            real = sniff_format(path)
            logger.info("parse .doc file=%s detected_format=%s", filename, real)
            if real == "docx":
                return parse_docx(path)
            if real == "pdf":
                return parse_pdf(path)
            if real == "html":
                return parse_html(path)
            if real == "rtf":
                return parse_rtf(path)
            return parse_doc(path)
        if suffix in {".txt", ".md", ".markdown"}:
            return parse_text(path)
        raise ValueError(f"Unsupported file: {filename}")
