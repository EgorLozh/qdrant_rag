import logging
from pathlib import Path
from uuid import UUID, uuid4

from app.core.exceptions import UnsupportedFileTypeError

logger = logging.getLogger(__name__)
from app.core.models import IngestJob, JobStatus
from app.core.ports import (
    ChunkerPort,
    DocumentIndexPort,
    DocumentParserPort,
    JobStorePort,
)
from app.core.services.collection_service import CollectionService


class IngestService:
    def __init__(
        self,
        collection_service: CollectionService,
        document_index: DocumentIndexPort,
        parser: DocumentParserPort,
        chunker: ChunkerPort,
        job_store: JobStorePort,
        upload_dir: str,
    ) -> None:
        self._collections = collection_service
        self._document_index = document_index
        self._parser = parser
        self._chunker = chunker
        self._job_store = job_store
        self._upload_dir = Path(upload_dir)

    def start_ingest(self, collection_name: str, file_path: Path, filename: str) -> IngestJob:
        self._collections.ensure_exists(collection_name)
        if not self._parser.supports(filename):
            raise UnsupportedFileTypeError(filename)

        job = IngestJob(
            id=uuid4(),
            collection_name=collection_name,
            filename=filename,
        )
        return self._job_store.create(job)

    def run_ingest(self, job_id: UUID, file_path: Path, filename: str) -> None:
        job = self._job_store.get(job_id)
        if job is None:
            logger.error("ingest job_id=%s not found in job store", job_id)
            return

        logger.info(
            "ingest started job_id=%s collection=%s file=%s path=%s",
            job_id,
            job.collection_name,
            filename,
            file_path,
        )
        self._job_store.update_status(job_id, JobStatus.RUNNING)
        try:
            text = self._parser.parse(str(file_path), filename)
            logger.info(
                "ingest parsed job_id=%s chars=%d preview=%r",
                job_id,
                len(text),
                text[:120] if text else "",
            )
            chunks = self._chunker.split(text, filename)
            if not chunks:
                logger.warning(
                    "ingest no chunks job_id=%s — empty text after parse/chunk",
                    job_id,
                )
                self._job_store.update_status(
                    job_id, JobStatus.COMPLETED, chunks_indexed=0
                )
                return

            logger.info("ingest embedding+upsert job_id=%s chunks=%d", job_id, len(chunks))
            count = self._document_index.insert_chunks(job.collection_name, chunks)
            self._job_store.update_status(
                job_id, JobStatus.COMPLETED, chunks_indexed=count
            )
            logger.info("ingest completed job_id=%s chunks_indexed=%d", job_id, count)
        except Exception as exc:
            logger.exception("ingest failed job_id=%s", job_id)
            self._job_store.update_status(
                job_id, JobStatus.FAILED, error=str(exc)
            )
        finally:
            if file_path.exists():
                file_path.unlink(missing_ok=True)

    def get_job(self, job_id: UUID) -> IngestJob | None:
        return self._job_store.get(job_id)

    def save_upload(self, filename: str, content: bytes) -> Path:
        self._upload_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(filename).name
        path = self._upload_dir / f"{uuid4().hex}_{safe_name}"
        path.write_bytes(content)
        return path
