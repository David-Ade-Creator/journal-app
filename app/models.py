from datetime import date, datetime, timezone
from typing import Optional
from uuid import UUID, uuid4

from sqlmodel import Field, SQLModel


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class EntryBase(SQLModel):
    title: Optional[str] = Field(default=None, max_length=200)
    body: str = Field(min_length=1)
    # The day the entry is about, which can differ from when it was typed.
    entry_date: date = Field(default_factory=date.today, index=True)


class Entry(EntryBase, table=True):
    uuid: UUID = Field(default_factory=uuid4, primary_key=True)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    # Set when the entry's current text has been embedded; None means "needs
    # (re)indexing" — /ask indexes these before searching.
    indexed_at: Optional[datetime] = Field(default=None)


class EntryChunk(SQLModel, table=True):
    """One embedded piece of an entry (long entries are split into several)."""

    uuid: UUID = Field(default_factory=uuid4, primary_key=True)
    entry_uuid: UUID = Field(foreign_key="entry.uuid", index=True)
    chunk_index: int
    text: str
    embedding: bytes  # float32 vector, see app/rag.py
    embed_model: str


class EntryCreate(EntryBase):
    pass


class EntryUpdate(SQLModel):
    title: Optional[str] = Field(default=None, max_length=200)
    body: Optional[str] = Field(default=None, min_length=1)
    entry_date: Optional[date] = None


class EntryRead(EntryBase):
    uuid: UUID
    created_at: datetime
    updated_at: datetime
    indexed_at: Optional[datetime] = None  # None = not searchable by /ask yet


class EntryList(SQLModel):
    items: list[EntryRead]
    total: int
    offset: int
    limit: int


class AskRequest(SQLModel):
    question: str = Field(min_length=1)
    from_date: Optional[date] = None
    to_date: Optional[date] = None
    top_k: int = Field(default=8, ge=1, le=30)


class AskSource(SQLModel):
    n: int  # the [n] the answer cites
    entry_uuid: UUID
    entry_date: date
    title: Optional[str]
    excerpt: str
    score: float
    cited: bool


class AskResponse(SQLModel):
    answer: str
    sources: list[AskSource]
