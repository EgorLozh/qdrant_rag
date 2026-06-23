import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status

from app.api.schemas.parse import ParseResponse
from app.config import settings
from app.core.exceptions import UnsupportedFileTypeError
from app.core.ports import DocumentParserPort
from app.infra.parsers import CompositeDocumentParser

logger = logging.getLogger(__name__)

router = APIRouter(tags=["parse"])


def get_parser() -> DocumentParserPort:
    return CompositeDocumentParser()


@router.post("/parse", response_model=ParseResponse)
async def parse_document(
    file: UploadFile,
    parser: DocumentParserPort = Depends(get_parser),
) -> ParseResponse:
    if not file.filename:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "filename is required")

    if not parser.supports(file.filename):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"Unsupported file type: {file.filename}",
        )

    content = await file.read()
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"File exceeds {settings.max_upload_mb} MB limit",
        )

    suffix = Path(file.filename).suffix
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        text = parser.parse(tmp_path, file.filename)
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except Exception as exc:
        logger.exception("parse failed filename=%s", file.filename)
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return ParseResponse(
        filename=file.filename,
        char_count=len(text),
        word_count=len(text.split()),
        text=text,
    )
