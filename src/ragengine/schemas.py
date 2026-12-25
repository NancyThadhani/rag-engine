from pydantic import BaseModel, Field


class Chunk(BaseModel):
    id: str
    source: str
    index: int
    text: str
    pages: list[int]
    headings: list[str] = Field(default_factory=list)
    has_table: bool = False


class Hit(BaseModel):
    chunk: Chunk
    score: float
    ranks: dict[str, int] = Field(default_factory=dict)


class SearchResult(BaseModel):
    hits: list[Hit]
    timings_ms: dict[str, float]


class Citation(BaseModel):
    number: int
    source: str
    pages: list[int]
    text: str


class Answer(BaseModel):
    text: str
    citations: list[Citation]
    refused: bool
