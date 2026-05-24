from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    qdrant: bool
    embedding: bool
    ollama: bool
