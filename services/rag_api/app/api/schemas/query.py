from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class SourceItem(BaseModel):
    source_filename: str
    chunk_index: int | None = None
    score: float | None = None
    text_preview: str = ""


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceItem]


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class RetrieveResponse(BaseModel):
    sources: list[SourceItem]
