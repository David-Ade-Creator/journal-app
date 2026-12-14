"""Chunks and their embeddings: everything that writes or searches them."""

import re
from uuid import UUID

import numpy as np
from sqlmodel import Session, delete, select

import config
from models import utc_now
from models.chunk import Chunk
from models.entry import Entry
from models.rag.journal_qa import llm


def unit(v: np.ndarray) -> np.ndarray:
    """Scale a vector to length 1, so cosine similarity is just a dot product."""
    norm = np.linalg.norm(v)
    return v / norm if norm else v


def header(entry: Entry) -> str:
    """Date and title, put in front of every chunk when embedding, so a chunk from
    the middle of an entry still knows which day it's from."""
    return entry.entry_date.isoformat() + (f" — {entry.title}" if entry.title else "")


# ---------- saving ----------

def chunk_text(body: str, max_chars: int | None = None) -> list[str]:
    """Split into paragraphs (blank lines), then glue neighbouring paragraphs
    together up to max_chars. A paragraph that's too long on its own is split at
    sentence ends. Most journal entries come out as a single chunk."""
    max_chars = max_chars or config.MAX_CHUNK_CHARS
    pieces = []
    for para in re.split(r"\n\s*\n", body.strip()):
        if len(para) <= max_chars:
            pieces.append(para)
        else:
            pieces += re.split(r"(?<=[.!?])\s+", para)

    chunks: list[str] = []
    for piece in pieces:
        if chunks and len(chunks[-1]) + len(piece) + 2 <= max_chars:  # +2 for the "\n\n"
            chunks[-1] += "\n\n" + piece
        else:
            chunks.append(piece)
    return chunks


def index(session: Session, entry: Entry) -> None:
    """Embed an entry's chunks."""
    head = header(entry)
    chunks = chunk_text(entry.body)
    vectors = [unit(llm.embed(f"{head}\n{c}", "search_document")) for c in chunks]  # before touching the DB

    delete_chunks(session, entry.uuid)
    for position, (chunk_body, vector) in enumerate(zip(chunks, vectors)):
        session.add(Chunk(entry_uuid=entry.uuid, position=position, text=chunk_body, embedding=vector.tobytes()))
    entry.indexed_at = utc_now()
    session.add(entry)
    session.commit()


def index_missing(session: Session) -> int:
    """Embed every entry saved while Ollama was down (indexed_at is None)."""
    missing = session.exec(select(Entry).where(Entry.indexed_at == None)).all()  # noqa: E711
    for entry in missing:
        index(session, entry)
    return len(missing)


def delete_chunks(session: Session, entry_uuid: UUID | None = None) -> None:
    """Delete an entry's chunks (or every chunk)."""
    stmt = delete(Chunk)
    if entry_uuid is not None:
        stmt = stmt.where(Chunk.entry_uuid == entry_uuid)
    session.exec(stmt)


# ---------- searching ----------

def top_k_similar(query: np.ndarray, vectors: list[bytes], k: int) -> list[tuple[int, float]]:
    """(index, score) of the k stored vectors most similar to `query`, best first."""
    matrix = np.array([np.frombuffer(v, dtype=np.float32) for v in vectors])
    scores = matrix @ query               # cosine similarity: everything is unit length
    best = np.argsort(-scores)[:k]        # highest score first, keep k
    return [(int(i), float(scores[i])) for i in best]
