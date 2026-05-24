from llama_index.core.embeddings import BaseEmbedding

from app.infra.remote_embedding import RemoteEmbeddingClient


class RemoteLlamaEmbedding(BaseEmbedding):
    """LlamaIndex adapter over Local Embedding Service HTTP API."""

    def __init__(self, client: RemoteEmbeddingClient) -> None:
        super().__init__()
        self._client = client

    @classmethod
    def class_name(cls) -> str:
        return "RemoteLlamaEmbedding"

    @property
    def model_name(self) -> str:
        return "bge-m3-remote"

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._client.embed_text(text)

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_texts(texts)

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._client.embed_text(query)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._get_text_embedding(text)

    async def _aget_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._get_text_embeddings(texts)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)
