from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from app.infra.rag.embedding_adapter import RemoteLlamaEmbedding
from app.infra.remote_embedding import RemoteEmbeddingClient


def build_vector_store_index(
    collection_name: str,
    qdrant_client: QdrantClient,
    embedding_client: RemoteEmbeddingClient,
) -> VectorStoreIndex:
    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=collection_name,
    )
    embed_model = RemoteLlamaEmbedding(embedding_client)
    return VectorStoreIndex.from_vector_store(
        vector_store,
        embed_model=embed_model,
    )
