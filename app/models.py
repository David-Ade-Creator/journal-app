from datetime import date, datetime, timezone
from typing import Optional
from uuid import UUID, uuid4

from sqlmodel import Field, SQLModel


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ---------- the one table ----------

class EntryBase(SQLModel):
    """The fields you write. Also the request body for POST /entries."""

    title: Optional[str] = Field(default=None, max_length=200)
    body: str = Field(min_length=1)
    entry_date: date = Field(default_factory=date.today, index=True)  # the day it's about


class Entry(EntryBase, table=True):
    uuid: UUID = Field(default_factory=uuid4, primary_key=True)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    # RAG: the entry's embedding (float32 vector as bytes). None = not embedded
    # yet (new/edited while Ollama was down) — /ask fills these in first.
    embedding: Optional[bytes] = None
    indexed_at: Optional[datetime] = None  # when `embedding` was last computed


# ---------- API shapes ----------

class EntryUpdate(SQLModel):
    """PATCH body: every field optional, only the ones you send change."""

    title: Optional[str] = Field(default=None, max_length=200)
    body: Optional[str] = Field(default=None, min_length=1)
    entry_date: Optional[date] = None


class EntryRead(EntryBase):
    uuid: UUID
    created_at: datetime
    updated_at: datetime
    indexed_at: Optional[datetime] = None  # None = /ask can't find it yet


class EntryList(SQLModel):
    items: list[EntryRead]
    total: int
    offset: int
    limit: int


class AskRequest(SQLModel):
    question: str = Field(min_length=1)
    from_date: Optional[date] = None
    to_date: Optional[date] = None
    top_k: int = Field(default=8, ge=1, le=30)  # how many entries the model reads


class AskSource(SQLModel):
    n: int  # the [n] the answer cites
    entry_uuid: UUID
    entry_date: date
    title: Optional[str]
    excerpt: str
    score: float  # similarity to the question, higher = closer
    cited: bool


class AskResponse(SQLModel):
    answer: str
    sources: list[AskSource]
