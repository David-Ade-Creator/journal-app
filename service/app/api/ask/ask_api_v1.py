from typing import Annotated

import fastapi
from fastapi import Depends
from sqlmodel import Session, update

from config import get_session
from models.entry import Entry
from models.question_answer.ask_v1 import AskRequest, AskResponse
from models.rag.journal_qa import engine, store

router = fastapi.APIRouter(prefix="/v1", tags=["ask"])
SessionDep = Annotated[Session, Depends(get_session)]


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, session: SessionDep) -> AskResponse:
    return engine.ask(session, request.question, request.top_k, request.from_date, request.to_date)


@router.post("/reindex")
def reindex(session: SessionDep) -> dict:
    """Re-embed every entry, e.g. after changing JOURNAL_EMBED_MODEL."""
    store.delete_chunks(session)
    session.exec(update(Entry).values(indexed_at=None))
    session.commit()
    return {"indexed": store.index_missing(session)}
