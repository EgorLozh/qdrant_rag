from llama_index.core.schema import TextNode
from qdrant_client import QdrantClient

from app.core.models import Chunk
from app.core.ports import DocumentIndexPort
from app.infra.rag.index_factory import build_vector_store_index
from app.infra.remote_embedding import RemoteEmbeddingClient


class LlamaIndexDocumentIndex(DocumentIndexPort):
    def __init__(
        self,
        qdrant_client: QdrantClient,
        embedding_client: RemoteEmbeddingClient,
    ) -> None:
        self._qdrant = qdrant_client
        self._embedding_client = embedding_client

    def insert_chunks(self, collection_name: str, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0

        nodes = [
            TextNode(
                text=chunk.text,
                metadata={
                    "source_filename": chunk.source_filename,
                    "chunk_index": chunk.chunk_index,
                },
            )
            for chunk in chunks
        ]
        index = build_vector_store_index(
            collection_name,
            self._qdrant,
            self._embedding_client,
        )
        index.insert_nodes(nodes)
        return len(nodes)
