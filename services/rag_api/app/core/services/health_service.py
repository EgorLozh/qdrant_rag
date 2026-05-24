from app.core.models import HealthStatus
from app.core.ports import CollectionAdminPort, EmbeddingPort, LLMPort


class HealthService:
    def __init__(
        self,
        collection_admin: CollectionAdminPort,
        embedding: EmbeddingPort,
        llm: LLMPort,
    ) -> None:
        self._collection_admin = collection_admin
        self._embedding = embedding
        self._llm = llm

    def check(self) -> HealthStatus:
        qdrant_ok = self._collection_admin.ping()
        embedding_ok = self._embedding.ping()
        ollama_ok = self._llm.ping()
        all_ok = qdrant_ok and embedding_ok and ollama_ok
        return HealthStatus(
            status="ok" if all_ok else "degraded",
            qdrant=qdrant_ok,
            embedding=embedding_ok,
            ollama=ollama_ok,
        )
