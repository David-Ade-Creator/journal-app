"""Saving and loading entries. Saving always stores first, then indexes."""

import logging
from uuid import UUID

from fastapi import HTTPException
from sqlmodel import Session

from models.entry import Entry
from models.rag.journal_qa import llm, store

logger = logging.getLogger("journal")


def get_or_404(session: Session, entry_uuid: UUID) -> Entry:
    entry = session.get(Entry, entry_uuid)
    if entry is None:
        raise HTTPException(status_code=404, detail="Entry not found")
    return entry


def save_and_index(session: Session, entry: Entry) -> Entry:
    """Save first, then embed. If Ollama is down the entry is still saved and /ask
    embeds it later. Old chunks go immediately, so outdated text is never searchable."""
    store.delete_chunks(session, entry.uuid)
    entry.indexed_at = None
    session.add(entry)
    session.commit()
    try:
        store.index(session, entry)
    except llm.AIUnavailable as e:
        logger.warning("Entry %s saved but not indexed: %s", entry.uuid, e)
    session.refresh(entry)
    return entry


def delete_entry(session: Session, entry: Entry) -> None:
    store.delete_chunks(session, entry.uuid)
    session.delete(entry)
    session.commit()
