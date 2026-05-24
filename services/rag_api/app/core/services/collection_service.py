from app.core.exceptions import CollectionAlreadyExistsError, CollectionNotFoundError
from app.core.ports import CollectionAdminPort


class CollectionService:
    def __init__(self, collection_admin: CollectionAdminPort) -> None:
        self._admin = collection_admin

    def create(self, name: str) -> None:
        if self._admin.collection_exists(name):
            raise CollectionAlreadyExistsError(name)
        self._admin.create_collection(name)

    def list_all(self) -> list[str]:
        return self._admin.list_collections()

    def delete(self, name: str) -> None:
        self.ensure_exists(name)
        self._admin.delete_collection(name)

    def stats(self, name: str) -> dict:
        self.ensure_exists(name)
        return self._admin.get_collection_stats(name)

    def ensure_exists(self, name: str) -> None:
        if not self._admin.collection_exists(name):
            raise CollectionNotFoundError(name)
