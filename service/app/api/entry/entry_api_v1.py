from datetime import date
from typing import Annotated, Optional
from uuid import UUID

import fastapi
from fastapi import Depends, HTTPException, Query
from sqlmodel import Session, func, select

from config import get_session
from models import utc_now
from models.entry import Entry, EntryBase, EntryList, EntryRead, EntryUpdate
from service.entry_service import delete_entry, get_or_404, save_and_index

router = fastapi.APIRouter(prefix="/v1/entries", tags=["entries"])
SessionDep = Annotated[Session, Depends(get_session)]


@router.post("", response_model=EntryRead, status_code=201)
def create_entry(entry_in: EntryBase, session: SessionDep) -> Entry:
    return save_and_index(session, Entry.model_validate(entry_in))


@router.get("", response_model=EntryList)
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


@router.get("/{entry_uuid}", response_model=EntryRead)
def get_entry(entry_uuid: UUID, session: SessionDep) -> Entry:
    return get_or_404(session, entry_uuid)


@router.patch("/{entry_uuid}", response_model=EntryRead)
def update_entry(entry_uuid: UUID, entry_in: EntryUpdate, session: SessionDep) -> Entry:
    entry = get_or_404(session, entry_uuid)
    changes = entry_in.model_dump(exclude_unset=True)
    for field in ("body", "entry_date"):
        if field in changes and changes[field] is None:
            raise HTTPException(status_code=422, detail=f"{field} cannot be null")
    entry.sqlmodel_update(changes)
    entry.updated_at = utc_now()
    return save_and_index(session, entry)


@router.delete("/{entry_uuid}", status_code=204)
def remove_entry(entry_uuid: UUID, session: SessionDep) -> None:
    delete_entry(session, get_or_404(session, entry_uuid))
