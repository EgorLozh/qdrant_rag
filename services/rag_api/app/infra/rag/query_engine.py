from qdrant_client import QdrantClient

from app.core.models import QueryResult
from app.core.ports import LLMPort, QueryEnginePort
from app.infra.rag.index_factory import build_vector_store_index
from app.infra.rag.prompts import build_qa_prompt
from app.infra.remote_embedding import RemoteEmbeddingClient


class LlamaIndexQueryEngine(QueryEnginePort):
    def __init__(
        self,
        qdrant_client: QdrantClient,
        embedding_client: RemoteEmbeddingClient,
        llm: LLMPort,
    ) -> None:
        self._qdrant = qdrant_client
        self._embedding_client = embedding_client
        self._llm = llm

    def query(self, collection_name: str, question: str, top_k: int) -> QueryResult:
        index = build_vector_store_index(
            collection_name,
            self._qdrant,
            self._embedding_client,
        )
        retriever = index.as_retriever(similarity_top_k=top_k)
        nodes = retriever.retrieve(question)

        context_blocks: list[tuple[str, str]] = []
        sources: list[dict] = []
        for node in nodes:
            meta = node.metadata or {}
            filename = meta.get("source_filename", "unknown")
            text = node.get_content()
            context_blocks.append((filename, text))
            sources.append(
                {
                    "source_filename": filename,
                    "chunk_index": meta.get("chunk_index"),
                    "score": getattr(node, "score", None),
                    "text_preview": text[:300] if text else "",
                }
            )

        prompt = build_qa_prompt(question, context_blocks)
        answer = self._llm.complete(prompt)
        return QueryResult(answer=answer, sources=sources)

    def retrieve(self, collection_name: str, question: str, top_k: int) -> list[dict]:
        index = build_vector_store_index(
            collection_name,
            self._qdrant,
            self._embedding_client,
        )
        retriever = index.as_retriever(similarity_top_k=top_k)
        nodes = retriever.retrieve(question)

        sources: list[dict] = []
        for node in nodes:
            meta = node.metadata or {}
            text = node.get_content()
            sources.append(
                {
                    "source_filename": meta.get("source_filename", "unknown"),
                    "chunk_index": meta.get("chunk_index"),
                    "score": getattr(node, "score", None),
                    "text_preview": text[:300] if text else "",
                    "text": text,
                }
            )
        return sources
