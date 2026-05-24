from pydantic import BaseModel, Field


class CollectionCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)


class CollectionResponse(BaseModel):
    name: str


class CollectionStats(BaseModel):
    name: str
    points_count: int | None = None
    status: str | None = None
