
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        description="Question about the PDF document",
    )


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[dict] = []
