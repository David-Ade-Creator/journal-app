import json
from typing import Annotated

import fastapi
from fastapi import Depends
from fastapi.responses import StreamingResponse
from sqlmodel import Session, update

from config import get_session
from models.entry import Entry
from models.question_answer.ask_v1 import AskRequest, AskResponse
from models.rag.journal_qa import engine, llm, prompt, store

router = fastapi.APIRouter(prefix="/v1", tags=["ask"])
SessionDep = Annotated[Session, Depends(get_session)]


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, session: SessionDep) -> AskResponse:
    return engine.ask(session, request.question, request.top_k, request.from_date, request.to_date)


def sse(event: str, data) -> str:
    """One Server-Sent Event."""
    if hasattr(data, "model_dump"):
        data = data.model_dump(mode="json")
    elif isinstance(data, list):
        data = [d.model_dump(mode="json") for d in data]
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/ask/stream")
def ask_stream(request: AskRequest, session: SessionDep) -> StreamingResponse:
    """Same as /ask, streamed as Server-Sent Events: `sources`, then `token` per piece
    of the answer, then `done` with the full AskResponse (or `error`).

    Retrieval happens before the stream starts, so "Ollama is down" is still a plain
    503; the stream itself never touches the database."""
    hits, queries = engine.prepare(session, request.question, request.top_k, request.from_date, request.to_date)

    def events():
        if not hits:
            yield sse("done", AskResponse(answer=prompt.NO_ENTRIES, sources=[], queries=queries))
            return
        try:
            for event, data in engine.stream_answer(request.question, hits, queries):
                yield sse(event, {"text": data} if event == "token" else data)
        except llm.AIUnavailable as e:
            yield sse("error", {"detail": f"Local model unavailable: {e}"})

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.post("/reindex")
def reindex(session: SessionDep) -> dict:
    """Re-embed every entry, e.g. after changing JOURNAL_EMBED_MODEL."""
    store.delete_chunks(session)
    session.exec(update(Entry).values(indexed_at=None))
    session.commit()
    return {"indexed": store.index_missing(session)}
