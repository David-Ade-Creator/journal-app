import logging
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Optional
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse
from sqlmodel import Session, delete, func, select

from app.db import get_session, init_db
from app.models import (
    AskRequest,
    AskResponse,
    Entry,
    EntryChunk,
    EntryCreate,
    EntryList,
    EntryRead,
    EntryUpdate,
    utc_now,
)
from app.rag import AI, AIUnavailable, answer_question, get_ai, index_entry, index_pending

logger = logging.getLogger("journal")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="Journal", lifespan=lifespan)

SessionDep = Annotated[Session, Depends(get_session)]
AIDep = Annotated[AI, Depends(get_ai)]


INDEX_HTML = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
def web_ui() -> FileResponse:
    return FileResponse(INDEX_HTML)


def _get_or_404(session: Session, entry_uuid: UUID) -> Entry:
    entry = session.get(Entry, entry_uuid)
    if entry is None:
        raise HTTPException(status_code=404, detail="Entry not found")
    return entry


def _try_index(session: Session, ai: AI, entry: Entry) -> None:
    """Saving an entry must never fail because Ollama is down; the entry stays
    unindexed and /ask (or /reindex) picks it up later."""
    try:
        index_entry(session, ai, entry)
    except AIUnavailable as e:
        logger.warning("Entry %s saved but not indexed: %s", entry.uuid, e)
        session.rollback()


@app.post("/entries", response_model=EntryRead, status_code=201)
def create_entry(entry_in: EntryCreate, session: SessionDep, ai: AIDep) -> Entry:
    entry = Entry.model_validate(entry_in)
    session.add(entry)
    session.commit()
    session.refresh(entry)
    _try_index(session, ai, entry)
    session.refresh(entry)
    return entry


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
        pattern = f"%{q}%"
        stmt = stmt.where(Entry.body.ilike(pattern) | Entry.title.ilike(pattern))

    total = session.exec(select(func.count()).select_from(stmt.subquery())).one()
    items = session.exec(
        stmt.order_by(Entry.entry_date.desc(), Entry.created_at.desc())
        .offset(offset)
        .limit(limit)
    ).all()
    return EntryList(items=items, total=total, offset=offset, limit=limit)


@app.get("/entries/{entry_uuid}", response_model=EntryRead)
def get_entry(entry_uuid: UUID, session: SessionDep) -> Entry:
    return _get_or_404(session, entry_uuid)


@app.patch("/entries/{entry_uuid}", response_model=EntryRead)
def update_entry(
    entry_uuid: UUID, entry_in: EntryUpdate, session: SessionDep, ai: AIDep
) -> Entry:
    entry = _get_or_404(session, entry_uuid)
    changes = entry_in.model_dump(exclude_unset=True)
    if changes.get("body", "") is None or changes.get("entry_date", "") is None:
        raise HTTPException(status_code=422, detail="body and entry_date cannot be null")
    entry.sqlmodel_update(changes)
    entry.updated_at = utc_now()
    entry.indexed_at = None  # title/date/body are all part of the embedded text
    session.add(entry)
    session.commit()
    session.refresh(entry)
    _try_index(session, ai, entry)
    session.refresh(entry)
    return entry


@app.delete("/entries/{entry_uuid}", status_code=204)
def delete_entry(entry_uuid: UUID, session: SessionDep) -> Response:
    entry = _get_or_404(session, entry_uuid)
    session.exec(delete(EntryChunk).where(EntryChunk.entry_uuid == entry_uuid))
    session.delete(entry)
    session.commit()
    return Response(status_code=204)


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, session: SessionDep, ai: AIDep) -> AskResponse:
    try:
        return answer_question(
            session, ai, request.question, request.top_k, request.from_date, request.to_date
        )
    except AIUnavailable as e:
        raise HTTPException(status_code=503, detail=f"Local model unavailable: {e}")


@app.post("/reindex")
def reindex(session: SessionDep, ai: AIDep) -> dict:
    try:
        return {"indexed": index_pending(session, ai)}
    except AIUnavailable as e:
        raise HTTPException(status_code=503, detail=f"Local model unavailable: {e}")
