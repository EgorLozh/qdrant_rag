from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Chunk:
    text: str
    source_filename: str
    chunk_index: int


@dataclass
class IngestJob:
    id: UUID
    collection_name: str
    filename: str
    status: JobStatus = JobStatus.PENDING
    error: str | None = None
    chunks_indexed: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class QueryResult:
    answer: str
    sources: list[dict[str, Any]]


@dataclass
class HealthStatus:
    status: str
    qdrant: bool
    embedding: bool
    ollama: bool
