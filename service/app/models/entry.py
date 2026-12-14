from datetime import date, datetime
from typing import Optional
from uuid import UUID, uuid4

from sqlmodel import Field, SQLModel

import models


class EntryBase(SQLModel):
    """The fields you write. Also the request body for POST /v1/entries."""

    title: Optional[str] = Field(default=None, max_length=200)
    body: str = Field(min_length=1)
    entry_date: date = Field(default_factory=date.today, index=True)  # the day it's about


class Entry(EntryBase, table=True):
    uuid: UUID = Field(default_factory=uuid4, primary_key=True)
    created_at: datetime = Field(default_factory=lambda: models.utc_now())
    updated_at: datetime = Field(default_factory=lambda: models.utc_now())
    # When this entry's chunks were last embedded. None = not searchable yet
    # (new/edited while Ollama was down); /ask embeds these first.
    indexed_at: Optional[datetime] = None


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
