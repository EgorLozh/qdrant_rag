from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import settings


class QdrantCollectionAdmin:
    def __init__(self, client: QdrantClient) -> None:
        self._client = client
        self._vector_size = settings.vector_size

    def create_collection(self, name: str) -> None:
        self._client.create_collection(
            collection_name=name,
            vectors_config=qmodels.VectorParams(
                size=self._vector_size,
                distance=qmodels.Distance.COSINE,
            ),
        )

    def list_collections(self) -> list[str]:
        collections = self._client.get_collections()
        return [c.name for c in collections.collections]

    def delete_collection(self, name: str) -> None:
        self._client.delete_collection(collection_name=name)

    def collection_exists(self, name: str) -> bool:
        return name in self.list_collections()

    def get_collection_stats(self, name: str) -> dict[str, Any]:
        info = self._client.get_collection(collection_name=name)
        return {
            "name": name,
            "points_count": info.points_count,
            "status": str(info.status),
        }

    def ping(self) -> bool:
        try:
            self._client.get_collections()
            return True
        except Exception:
            return False
