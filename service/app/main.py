"""The journal service: FastAPI app, routers and the web page.

    PYTHONPATH=app uvicorn main:app      (or: make run-local)
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import fastapi
from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse

from api.ask import ask_api_v1
from api.entry import entry_api_v1
from api.feedback import feedback_api_v1
from config import init_db
from models.rag.journal_qa.llm import AIUnavailable

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: fastapi.FastAPI):
    init_db()
    yield


app = fastapi.FastAPI(title="Journal", lifespan=lifespan)
app.include_router(entry_api_v1.router)
app.include_router(ask_api_v1.router)
app.include_router(feedback_api_v1.router)


@app.exception_handler(AIUnavailable)
def ai_unavailable(request: Request, exc: AIUnavailable) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": f"Local model unavailable: {exc}"})


@app.get("/", include_in_schema=False)
def front_page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "front_page.html")
