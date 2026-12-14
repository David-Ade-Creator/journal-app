from datetime import date
from typing import Optional
from uuid import UUID

from sqlmodel import Field, SQLModel


class AskRequest(SQLModel):
    question: str = Field(min_length=1)
    from_date: Optional[date] = None
    to_date: Optional[date] = None
    top_k: int = Field(default=8, ge=1, le=30)  # how many chunks the model reads


class AskSource(SQLModel):
    n: int  # the [n] the answer cites
    entry_uuid: UUID
    entry_date: date
    title: Optional[str]
    excerpt: str
    score: float  # similarity to the question, higher = closer
    cited: bool


class CitationCheck(SQLModel):
    """One cited sentence of the answer, checked against the excerpts it cites."""

    sentence: str
    cited: list[int]
    supported: bool
    quote: str  # the words from the excerpt that back it up ("" if none)


class AskResponse(SQLModel):
    answer: str
    sources: list[AskSource]
    queries: list[str] = []  # what was actually searched for (question + rewrites)
    checks: Optional[list[CitationCheck]] = None  # None = citation check off or failed
