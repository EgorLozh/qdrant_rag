from functools import lru_cache

import httpx
from qdrant_client import QdrantClient

from app.config import settings
from app.core.services.collection_service import CollectionService
from app.core.services.health_service import HealthService
from app.core.services.ingest_service import IngestService
from app.core.services.query_service import QueryService
from app.infra.job_store import InMemoryJobStore
from app.infra.ollama_llm import OllamaLLMClient
from app.infra.parsers import CompositeDocumentParser
from app.infra.qdrant_admin import QdrantCollectionAdmin
from app.infra.rag.chunker import LlamaIndexChunker
from app.infra.rag.document_index import LlamaIndexDocumentIndex
from app.infra.rag.query_engine import LlamaIndexQueryEngine
from app.infra.remote_embedding import RemoteEmbeddingClient


@lru_cache
def get_qdrant_client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)


@lru_cache
def get_http_client() -> httpx.Client:
    return httpx.Client()


@lru_cache
def get_job_store() -> InMemoryJobStore:
    return InMemoryJobStore()


def get_collection_admin() -> QdrantCollectionAdmin:
    return QdrantCollectionAdmin(get_qdrant_client())


def get_embedding_client() -> RemoteEmbeddingClient:
    return RemoteEmbeddingClient(get_http_client())


def get_llm_client() -> OllamaLLMClient:
    return OllamaLLMClient(get_http_client())


def get_document_index() -> LlamaIndexDocumentIndex:
    return LlamaIndexDocumentIndex(
        get_qdrant_client(),
        get_embedding_client(),
    )


def get_collection_service() -> CollectionService:
    return CollectionService(get_collection_admin())


def get_health_service() -> HealthService:
    return HealthService(
        get_collection_admin(),
        get_embedding_client(),
        get_llm_client(),
    )


def get_ingest_service() -> IngestService:
    return IngestService(
        collection_service=get_collection_service(),
        document_index=get_document_index(),
        parser=CompositeDocumentParser(),
        chunker=LlamaIndexChunker(),
        job_store=get_job_store(),
        upload_dir=settings.upload_dir,
    )


def get_query_service() -> QueryService:
    return QueryService(
        collection_service=get_collection_service(),
        query_engine=LlamaIndexQueryEngine(
            qdrant_client=get_qdrant_client(),
            embedding_client=get_embedding_client(),
            llm=get_llm_client(),
        ),
    )
