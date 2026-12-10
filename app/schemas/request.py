
from pydantic import BaseModel, Field


# ---------------- ASK REQUEST ----------------

class AskRequest(BaseModel):

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Question about the PDF document",
    )

    conversation_id: int | None = Field(
        default=None,
        description="Existing conversation ID. Null creates a new conversation.",
    )


# ---------------- SOURCE RESPONSE ----------------

class SourceResponse(BaseModel):

    chunk_id: str

    page: int

    score: float


# ---------------- ASK RESPONSE ----------------

class AskResponse(BaseModel):

    question: str

    answer: str

    sources: list[SourceResponse] = Field(
        default_factory=list
    )

    calculation: dict | None = None

    conversation_id: int | None = None
