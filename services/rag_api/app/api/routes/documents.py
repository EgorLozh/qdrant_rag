import logging
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, UploadFile, status

logger = logging.getLogger(__name__)

from app.api.schemas.documents import IngestJobResponse
from app.config import settings
from app.core.exceptions import (
    CollectionNotFoundError,
    InvalidCollectionNameError,
    UnsupportedFileTypeError,
)
from app.core.models import IngestJob
from app.core.services.ingest_service import IngestService
from app.deps import get_ingest_service

router = APIRouter(tags=["documents"])


def _job_to_response(job: IngestJob) -> IngestJobResponse:
    return IngestJobResponse(
        id=job.id,
        collection_name=job.collection_name,
        filename=job.filename,
        status=job.status,
        error=job.error,
        chunks_indexed=job.chunks_indexed,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


@router.post(
    "/collections/{name}/documents",
    response_model=IngestJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    name: str,
    background_tasks: BackgroundTasks,
    file: UploadFile,
    service: IngestService = Depends(get_ingest_service),
) -> IngestJobResponse:
    if not file.filename:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "filename is required")

    content = await file.read()
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"File exceeds {settings.max_upload_mb} MB limit",
        )

    try:
        path = service.save_upload(file.filename, content)
        job = service.start_ingest(name, path, file.filename)
    except CollectionNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except InvalidCollectionNameError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    background_tasks.add_task(
        _run_ingest_background,
        service,
        job.id,
        path,
        file.filename,
    )
    return _job_to_response(job)


def _run_ingest_background(
    service: IngestService,
    job_id: UUID,
    path,
    filename: str,
) -> None:
    try:
        service.run_ingest(job_id, path, filename)
    except Exception:
        logger.exception("background ingest crashed job_id=%s", job_id)


@router.get("/jobs/{job_id}", response_model=IngestJobResponse)
def get_job_status(
    job_id: UUID,
    service: IngestService = Depends(get_ingest_service),
) -> IngestJobResponse:
    job = service.get_job(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Job '{job_id}' not found")
    return _job_to_response(job)
