from typing import Optional
from uuid import UUID

from sqlmodel import Field, SQLModel


class Chunk(SQLModel, table=True):
    """A piece of an entry plus its embedding. Short entries are one chunk.
    The source of truth for the search index (models/rag/journal_qa/store.py)."""

    id: Optional[int] = Field(default=None, primary_key=True)
    entry_uuid: UUID = Field(foreign_key="entry.uuid", index=True)
    position: int  # 0 = first chunk of the entry
    text: str
    embedding: bytes  # float32 vector as bytes
