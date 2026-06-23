from app.core.models import QueryResult
from app.core.ports import QueryEnginePort
from app.core.services.collection_service import CollectionService


class QueryService:
    def __init__(
        self,
        collection_service: CollectionService,
        query_engine: QueryEnginePort,
    ) -> None:
        self._collections = collection_service
        self._query_engine = query_engine

    def ask(self, collection_name: str, question: str, top_k: int = 5) -> QueryResult:
        self._collections.ensure_exists(collection_name)
        return self._query_engine.query(collection_name, question, top_k)

    def retrieve(self, collection_name: str, question: str, top_k: int = 5) -> list[dict]:
        self._collections.ensure_exists(collection_name)
        return self._query_engine.retrieve(collection_name, question, top_k)
