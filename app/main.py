import logging
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Optional
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from sqlmodel import Session, delete, func, select, update

from app import rag
from app.db import get_session, init_db
from app.models import (
    AskRequest,
    AskResponse,
    Chunk,
    Entry,
    EntryBase,
    EntryList,
    EntryRead,
    EntryUpdate,
    utc_now,
)

logger = logging.getLogger("journal")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="Journal", lifespan=lifespan)
SessionDep = Annotated[Session, Depends(get_session)]


@app.exception_handler(rag.AIUnavailable)
def ai_unavailable(request: Request, exc: rag.AIUnavailable) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": f"Local model unavailable: {exc}"})


@app.get("/", include_in_schema=False)
def web_ui() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


# ---------- helpers ----------

def get_or_404(session: Session, entry_uuid: UUID) -> Entry:
    entry = session.get(Entry, entry_uuid)
    if entry is None:
        raise HTTPException(status_code=404, detail="Entry not found")
    return entry


def save_and_index(session: Session, entry: Entry) -> Entry:
    """Save first, then embed. If Ollama is down the entry is still saved;
    /ask embeds it later. Old chunks go immediately, so outdated text is never
    searchable."""
    session.exec(delete(Chunk).where(Chunk.entry_uuid == entry.uuid))
    entry.indexed_at = None
    session.add(entry)
    session.commit()
    try:
        rag.index(session, entry)
    except rag.AIUnavailable as e:
        logger.warning("Entry %s saved but not indexed: %s", entry.uuid, e)
    session.refresh(entry)
    return entry


# ---------- CRUD ----------

@app.post("/entries", response_model=EntryRead, status_code=201)
def create_entry(entry_in: EntryBase, session: SessionDep) -> Entry:
    return save_and_index(session, Entry.model_validate(entry_in))


@app.get("/entries", response_model=EntryList)
def list_entries(
    session: SessionDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    from_date: Optional[date] = None,
    to_date: Optional[date] = None,
    q: Annotated[Optional[str], Query(description="Plain substring search")] = None,
) -> EntryList:
    stmt = select(Entry)
    if from_date:
        stmt = stmt.where(Entry.entry_date >= from_date)
    if to_date:
        stmt = stmt.where(Entry.entry_date <= to_date)
    if q:
        stmt = stmt.where(Entry.body.ilike(f"%{q}%") | Entry.title.ilike(f"%{q}%"))

    total = session.exec(select(func.count()).select_from(stmt.subquery())).one()
    items = session.exec(
        stmt.order_by(Entry.entry_date.desc(), Entry.created_at.desc()).offset(offset).limit(limit)
    ).all()
    return EntryList(items=items, total=total, offset=offset, limit=limit)


@app.get("/entries/{entry_uuid}", response_model=EntryRead)
def get_entry(entry_uuid: UUID, session: SessionDep) -> Entry:
    return get_or_404(session, entry_uuid)


@app.patch("/entries/{entry_uuid}", response_model=EntryRead)
def update_entry(entry_uuid: UUID, entry_in: EntryUpdate, session: SessionDep) -> Entry:
    entry = get_or_404(session, entry_uuid)
    changes = entry_in.model_dump(exclude_unset=True)
    for field in ("body", "entry_date"):
        if field in changes and changes[field] is None:
            raise HTTPException(status_code=422, detail=f"{field} cannot be null")
    entry.sqlmodel_update(changes)
    entry.updated_at = utc_now()
    return save_and_index(session, entry)


@app.delete("/entries/{entry_uuid}", status_code=204)
def delete_entry(entry_uuid: UUID, session: SessionDep) -> None:
    entry = get_or_404(session, entry_uuid)
    session.exec(delete(Chunk).where(Chunk.entry_uuid == entry_uuid))
    session.delete(entry)
    session.commit()


# ---------- RAG ----------

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, session: SessionDep) -> AskResponse:
    return rag.ask(session, request.question, request.top_k, request.from_date, request.to_date)


@app.post("/reindex")
def reindex(session: SessionDep) -> dict:
    """Re-embed every entry, e.g. after changing JOURNAL_EMBED_MODEL."""
    session.exec(delete(Chunk))
    session.exec(update(Entry).values(indexed_at=None))
    session.commit()
    return {"indexed": rag.index_missing(session)}
