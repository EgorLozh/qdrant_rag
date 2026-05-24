from datetime import datetime
from uuid import UUID

from pydantic import BaseModel

from app.core.models import JobStatus


class IngestJobResponse(BaseModel):
    id: UUID
    collection_name: str
    filename: str
    status: JobStatus
    error: str | None = None
    chunks_indexed: int = 0
    created_at: datetime
    updated_at: datetime
