import pytest
from fastapi.testclient import TestClient
from sqlmodel.pool import StaticPool

from config import get_session, init_db, make_engine
from main import app
from models.rag.journal_qa import llm
from sqlmodel import Session
from tests.fixtures.fake_ollama import FakeOllama


@pytest.fixture
def ai(monkeypatch):
    fake = FakeOllama()
    for name in ("embed", "chat", "chat_stream", "chat_json"):
        monkeypatch.setattr(llm, name, getattr(fake, name))
    return fake


@pytest.fixture
def engine(ai):
    """A fresh in-memory database with sqlite-vec loaded and the search index tables."""
    db = make_engine("sqlite://", poolclass=StaticPool)
    init_db(db)
    return db


@pytest.fixture
def client(engine):
    def test_session():
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_session] = test_session
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def make(client):
    def _make(**kw):
        r = client.post("/v1/entries", json={"body": "Went for a long walk.", **kw})
        assert r.status_code == 201, r.text
        return r.json()

    return _make
