
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Question about the PDF document",
    )


class SourceResponse(BaseModel):
    chunk_id: str
    page: int
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceResponse] = Field(default_factory=list)
    calculation: dict | None = None
