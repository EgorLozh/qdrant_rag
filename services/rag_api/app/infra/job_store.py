from datetime import datetime, timezone
from threading import Lock
from uuid import UUID

from app.core.models import IngestJob, JobStatus
from app.core.ports import JobStorePort


class InMemoryJobStore(JobStorePort):
    def __init__(self) -> None:
        self._jobs: dict[UUID, IngestJob] = {}
        self._lock = Lock()

    def create(self, job: IngestJob) -> IngestJob:
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: UUID) -> IngestJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update_status(
        self,
        job_id: UUID,
        status: JobStatus,
        *,
        error: str | None = None,
        chunks_indexed: int | None = None,
    ) -> IngestJob:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"Job {job_id} not found")
            job.status = status
            job.updated_at = datetime.now(timezone.utc)
            if error is not None:
                job.error = error
            if chunks_indexed is not None:
                job.chunks_indexed = chunks_indexed
            return job
