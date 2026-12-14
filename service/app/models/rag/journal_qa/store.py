"""Chunks and the search index: everything that writes or searches them.

    chunk       table: text + embedding bytes (the source of truth)
    chunk_vec   sqlite-vec index: nearest neighbours computed inside SQLite
    chunk_fts   FTS5 keyword index (BM25 ranking, "runs" also matches "running")

Both indexes are keyed by chunk.id and can always be rebuilt from the chunk table
without re-embedding (rebuild_if_stale). Chunks are only deleted via delete_chunks(),
so the index never points at nothing.
"""

import re
from datetime import date
from uuid import UUID

import numpy as np
from sqlalchemy import text
from sqlmodel import Session, delete, func, select

import config
from models import utc_now
from models.chunk import Chunk
from models.entry import Entry
from models.rag.journal_qa import llm


def sql(session: Session, query: str, **params):
    return session.connection().execute(text(query), params)


def unit(v: np.ndarray) -> np.ndarray:
    """Scale a vector to length 1, so cosine similarity is just a dot product."""
    norm = np.linalg.norm(v)
    return v / norm if norm else v


def header(entry: Entry) -> str:
    """Date and title, put in front of every chunk when embedding and indexing, so a
    chunk from the middle of an entry still knows which day it's from."""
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
    """Embed an entry's chunks and add them to the search index."""
    head = header(entry)
    chunks = chunk_text(entry.body)
    vectors = [unit(llm.embed(f"{head}\n{c}", "search_document")) for c in chunks]  # before touching the DB

    delete_chunks(session, entry.uuid)
    for position, (chunk_body, vector) in enumerate(zip(chunks, vectors)):
        chunk = Chunk(entry_uuid=entry.uuid, position=position, text=chunk_body, embedding=vector.tobytes())
        session.add(chunk)
        session.flush()  # gives the chunk its id, which the search index is keyed by
        add_to_index(session, chunk, entry)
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
    """Delete an entry's chunks (or every chunk) and their search-index rows."""
    if entry_uuid is None:
        clear_index(session)
        session.exec(delete(Chunk))
        return
    for chunk_id in session.exec(select(Chunk.id).where(Chunk.entry_uuid == entry_uuid)).all():
        sql(session, "DELETE FROM chunk_fts WHERE rowid = :id", id=chunk_id)
        if has_vectors(session):
            sql(session, "DELETE FROM chunk_vec WHERE chunk_id = :id", id=chunk_id)
    session.exec(delete(Chunk).where(Chunk.entry_uuid == entry_uuid))


# ---------- the index tables ----------

def create_index_tables(session: Session, dim: int | None = None) -> None:
    """The FTS table needs nothing; the vector table needs the embedding size,
    so it's created when the first vector arrives."""
    sql(session, "CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(text, tokenize='porter unicode61')")
    if dim:
        sql(session, f"""CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vec USING vec0(
            chunk_id INTEGER PRIMARY KEY,
            entry_date TEXT,
            embedding FLOAT[{dim}] distance_metric=cosine)""")


def has_vectors(session: Session) -> bool:
    return sql(session, "SELECT 1 FROM sqlite_master WHERE name = 'chunk_vec'").first() is not None


def add_to_index(session: Session, chunk: Chunk, entry: Entry) -> None:
    """The header is indexed too, so a keyword search for a title word finds every chunk."""
    create_index_tables(session, dim=len(chunk.embedding) // 4)  # float32 = 4 bytes
    sql(session, "INSERT INTO chunk_fts (rowid, text) VALUES (:id, :text)",
        id=chunk.id, text=f"{header(entry)}\n{chunk.text}")
    sql(session, "INSERT INTO chunk_vec (chunk_id, entry_date, embedding) VALUES (:id, :d, :e)",
        id=chunk.id, d=entry.entry_date.isoformat(), e=chunk.embedding)


def clear_index(session: Session) -> None:
    """Drop the whole index. The vector table is recreated at the next add,
    with the new embedding size if the model changed."""
    sql(session, "DROP TABLE IF EXISTS chunk_fts")
    sql(session, "DROP TABLE IF EXISTS chunk_vec")
    create_index_tables(session)


def rebuild_if_stale(session: Session) -> None:
    """On startup: if the index doesn't cover every chunk (a database from before
    the index existed, or a crash mid-save), rebuild it from the chunk table."""
    create_index_tables(session)
    chunks = session.exec(select(func.count()).select_from(Chunk)).one()
    if chunks == sql(session, "SELECT count(*) FROM chunk_fts").scalar():
        return
    clear_index(session)
    for chunk, entry in session.exec(select(Chunk, Entry).join(Entry)).all():
        add_to_index(session, chunk, entry)
    session.commit()


# ---------- searching: each returns chunk ids, best first ----------

def date_filter(column: str, from_date: date | None, to_date: date | None) -> str:
    return (f" AND {column} >= :from_date" if from_date else "") + (f" AND {column} <= :to_date" if to_date else "")


def vector_search(session: Session, query: np.ndarray, n: int, from_date: date | None = None,
                  to_date: date | None = None) -> list[int]:
    """Nearest neighbours by cosine distance. The date filter runs inside the
    search, so a narrow range still returns n results."""
    if not has_vectors(session):
        return []
    rows = sql(session, f"""SELECT chunk_id FROM chunk_vec
        WHERE embedding MATCH :q AND k = :n {date_filter('entry_date', from_date, to_date)}
        ORDER BY distance""",
        q=query.tobytes(), n=n, from_date=str(from_date), to_date=str(to_date))
    return [r[0] for r in rows]


STOPWORDS = set("""
a about after all am an and any are as at be been before but by can could did do does
for from had has have how i if in into is it its just me my of on or our so than that
the their them then there they this to up was we were what when where which who why
will with would you your ever much many
""".split())


def fts_query(question: str) -> str | None:
    """Question -> FTS5 query: the meaningful words, each quoted (so punctuation
    can't be read as FTS syntax), joined with OR."""
    words = [w for w in re.findall(r"\w+", question.lower()) if len(w) > 1 and w not in STOPWORDS]
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(words)) or None


def keyword_search(session: Session, question: str, n: int, from_date: date | None = None,
                   to_date: date | None = None) -> list[int]:
    match = fts_query(question)
    if match is None:
        return []
    rows = sql(session, f"""SELECT f.rowid FROM chunk_fts f
        JOIN chunk c ON c.id = f.rowid JOIN entry e ON e.uuid = c.entry_uuid
        WHERE chunk_fts MATCH :match {date_filter('e.entry_date', from_date, to_date)}
        ORDER BY bm25(chunk_fts) LIMIT :n""",          # bm25: lower = better
        match=match, n=n, from_date=str(from_date), to_date=str(to_date))
    return [r[0] for r in rows]


RRF_K = 60  # the standard constant: damps how much rank 1 beats rank 2


def fuse(*rankings: list[int]) -> list[int]:
    """Reciprocal rank fusion: each list gives a chunk 1 / (RRF_K + rank) points.
    Uses ranks, not scores, so different searches never need to be on one scale.
    A chunk near the top of several lists beats one at the top of only one."""
    points: dict[int, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            points[chunk_id] = points.get(chunk_id, 0) + 1 / (RRF_K + rank)
    return sorted(points, key=lambda chunk_id: -points[chunk_id])  # stable: ties keep first-seen order


def load(session: Session, chunk_ids: list[int]) -> dict[int, tuple[Chunk, Entry]]:
    """Fetch just these chunks with their entries."""
    rows = session.exec(select(Chunk, Entry).join(Entry).where(Chunk.id.in_(chunk_ids))).all()
    return {chunk.id: (chunk, entry) for chunk, entry in rows}
