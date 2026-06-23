from typing import Any, Protocol
from uuid import UUID

from app.core.models import Chunk, HealthStatus, IngestJob, JobStatus, QueryResult


class CollectionAdminPort(Protocol):
    def create_collection(self, name: str) -> None: ...

    def list_collections(self) -> list[str]: ...

    def delete_collection(self, name: str) -> None: ...

    def collection_exists(self, name: str) -> bool: ...

    def get_collection_stats(self, name: str) -> dict[str, Any]: ...

    def ping(self) -> bool: ...


class EmbeddingPort(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def ping(self) -> bool: ...


class DocumentIndexPort(Protocol):
    def insert_chunks(self, collection_name: str, chunks: list[Chunk]) -> int: ...


class LLMPort(Protocol):
    def complete(self, prompt: str) -> str: ...

    def ping(self) -> bool: ...


class DocumentParserPort(Protocol):
    def parse(self, path: str, filename: str) -> str: ...

    def supports(self, filename: str) -> bool: ...


class JobStorePort(Protocol):
    def create(self, job: IngestJob) -> IngestJob: ...

    def get(self, job_id: UUID) -> IngestJob | None: ...

    def update_status(
        self,
        job_id: UUID,
        status: JobStatus,
        *,
        error: str | None = None,
        chunks_indexed: int | None = None,
    ) -> IngestJob: ...


class ChunkerPort(Protocol):
    def split(self, text: str, source_filename: str) -> list[Chunk]: ...


class QueryEnginePort(Protocol):
    def query(self, collection_name: str, question: str, top_k: int) -> QueryResult: ...

    def retrieve(self, collection_name: str, question: str, top_k: int) -> list[dict[str, Any]]: ...
