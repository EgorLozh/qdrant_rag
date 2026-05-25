import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.router import api_router
from app.config import settings
from app.deps import get_http_client, get_qdrant_client
from app.logging_config import setup_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    get_qdrant_client()
    get_http_client()
    logger.info(
        "rag-api started qdrant=%s embedding=%s ollama=%s "
        "embed_batch_max=%s embed_http_timeout_sec=%s",
        settings.qdrant_url,
        settings.embedding_base_url,
        settings.ollama_base_url,
        settings.embed_batch_max,
        settings.embed_http_timeout_sec,
    )
    yield
    get_http_client().close()
    get_qdrant_client().close()


app = FastAPI(
    title="RAG API",
    description="Qdrant + LlamaIndex + remote embeddings + Ollama",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(api_router)


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "rag-api", "docs": "/docs"}
