import hashlib
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine
from sqlmodel.pool import StaticPool

from app.db import get_session
from app.main import app
from app.rag import AIUnavailable, get_ai

DIM = 256


class FakeAI:
    """Deterministic bag-of-words embeddings + a chat that cites excerpt 1."""

    embed_model = "fake-embed"

    def __init__(self):
        self.down = False
        self.last_user_prompt = None

    def _vec(self, text: str) -> list[float]:
        if self.down:
            raise AIUnavailable("fake outage")
        v = np.zeros(DIM, dtype=np.float32)
        for word in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1
        return v.tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)

    def chat(self, system, user):
        if self.down:
            raise AIUnavailable("fake outage")
        self.last_user_prompt = user
        return "You wrote about this [1]."


@pytest.fixture
def ai():
    return FakeAI()


@pytest.fixture
def client(ai):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    SQLModel.metadata.create_all(engine)

    def override_session():
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_ai] = lambda: ai
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def make(client):
    def _make(**kw):
        payload = {"body": "Went for a long walk.", **kw}
        r = client.post("/entries", json=payload)
        assert r.status_code == 201, r.text
        return r.json()

    return _make
