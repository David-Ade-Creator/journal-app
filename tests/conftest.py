import hashlib
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine
from sqlmodel.pool import StaticPool

from app import rag
from app.db import get_session
from app.main import app


class FakeOllama:
    """Stands in for rag.embed / rag.chat: word-count vectors (texts sharing
    words come out similar) and a chat that always cites excerpt 1."""

    def __init__(self):
        self.down = False
        self.last_user_prompt = None
        self.reply = "You wrote about this [1]."

    def embed(self, text, kind):
        if self.down:
            raise rag.AIUnavailable("fake outage")
        v = np.zeros(256, dtype=np.float32)
        for word in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1
        return v

    def chat(self, system, user):
        if self.down:
            raise rag.AIUnavailable("fake outage")
        self.last_user_prompt = user
        return self.reply


@pytest.fixture
def ai(monkeypatch):
    fake = FakeOllama()
    monkeypatch.setattr(rag, "embed", fake.embed)
    monkeypatch.setattr(rag, "chat", fake.chat)
    return fake


@pytest.fixture
def client(ai):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)

    def test_session():
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_session] = test_session
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def make(client):
    def _make(**kw):
        r = client.post("/entries", json={"body": "Went for a long walk.", **kw})
        assert r.status_code == 201, r.text
        return r.json()

    return _make
