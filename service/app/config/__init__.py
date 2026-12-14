"""Settings (env vars) and the database engine. Everything else reads from here."""

import os
from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import Engine
from sqlmodel import Session, SQLModel, create_engine

# The journal lives at the repo root, wherever the service is started from.
REPO_ROOT = Path(__file__).resolve().parents[3]
DATABASE_URL = os.getenv("JOURNAL_DATABASE_URL", f"sqlite:///{REPO_ROOT / 'journal.db'}")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("JOURNAL_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("JOURNAL_CHAT_MODEL", "qwen2.5:14b")

MAX_CHUNK_CHARS = 1200


# ---------- database ----------

def make_engine(url: str, **kwargs) -> Engine:
    return create_engine(url, connect_args={"check_same_thread": False}, **kwargs)


engine = make_engine(DATABASE_URL)


def init_db(db: Engine = engine) -> None:
    import models  # noqa: F401  (registers every table before create_all)

    SQLModel.metadata.create_all(db)


def get_session() -> Iterator[Session]:
    with Session(engine) as session:
        yield session
