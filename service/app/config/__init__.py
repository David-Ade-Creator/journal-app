"""Settings (env vars), feature flags and the database engine. Everything else reads from here.

Flags are read at call time (config.RERANK, not `from config import RERANK`), so the
eval and tests can switch them per run.
"""

import os
from collections.abc import Iterator
from pathlib import Path

import sqlite_vec
from sqlalchemy import Engine, event
from sqlmodel import Session, SQLModel, create_engine


def flag(name: str, default: bool) -> bool:
    return os.getenv(name, "1" if default else "0").lower() in ("1", "true", "yes", "on")


# The journal lives at the repo root, wherever the service is started from.
REPO_ROOT = Path(__file__).resolve().parents[3]
DATABASE_URL = os.getenv("JOURNAL_DATABASE_URL", f"sqlite:///{REPO_ROOT / 'journal.db'}")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("JOURNAL_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("JOURNAL_CHAT_MODEL", "qwen2.5:14b")
# The reranker only scores excerpts, so a smaller model does it: same recall@8 as the
# chat model on the eval, ~30% faster per question (docs/features/reranking.md).
RERANK_MODEL = os.getenv("JOURNAL_RERANK_MODEL", "qwen2.5:7b")

MAX_CHUNK_CHARS = 1200
SEARCH_MODE = os.getenv("JOURNAL_SEARCH", "vector")  # vector | hybrid | keyword (see DATA-PLANE.md)
CANDIDATES = 30          # shortlist size per search when fusing several rankings
RERANK_CANDIDATES = 20   # how many chunks the reranker scores before keeping top_k

# Extra LLM steps around retrieval and answering. Each costs one model call per question.
# Defaults set by the eval (DATA-PLANE.md): rerank lifted recall@8 0.949 -> 0.986; rewriting
# added nothing on top of it and made retrieval ~4x slower, so it's off.
QUERY_REWRITE = flag("JOURNAL_QUERY_REWRITE", False)   # question -> several search queries
RERANK = flag("JOURNAL_RERANK", True)                   # LLM re-orders the shortlist (~10 s)
CITATION_CHECK = flag("JOURNAL_CITATION_CHECK", True)   # verify each cited sentence


# ---------- database ----------

def make_engine(url: str, **kwargs) -> Engine:
    """A SQLite engine with the sqlite-vec extension loaded on every connection."""
    engine = create_engine(url, connect_args={"check_same_thread": False}, **kwargs)

    @event.listens_for(engine, "connect")
    def load_sqlite_vec(dbapi_connection, _record):
        dbapi_connection.enable_load_extension(True)
        sqlite_vec.load(dbapi_connection)
        dbapi_connection.enable_load_extension(False)

    return engine


engine = make_engine(DATABASE_URL)


def init_db(db: Engine = engine) -> None:
    import models  # noqa: F401  (registers every table before create_all)
    from models.rag.journal_qa import store

    SQLModel.metadata.create_all(db)
    with Session(db) as session:
        store.rebuild_if_stale(session)
        session.commit()


def get_session() -> Iterator[Session]:
    with Session(engine) as session:
        yield session
