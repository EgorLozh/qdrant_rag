from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter

from app.config import settings
from app.core.models import Chunk
from app.core.ports import ChunkerPort


class LlamaIndexChunker(ChunkerPort):
    def __init__(self) -> None:
        self._splitter = SentenceSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    def split(self, text: str, source_filename: str) -> list[Chunk]:
        if not text.strip():
            return []
        doc = Document(
            text=text,
            metadata={"source_filename": source_filename},
        )
        nodes = self._splitter.get_nodes_from_documents([doc])
        return [
            Chunk(
                text=node.get_content(),
                source_filename=source_filename,
                chunk_index=index,
            )
            for index, node in enumerate(nodes)
        ]
