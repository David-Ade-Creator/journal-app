"""The engine's extra steps (query rewriting). Each one must improve things when the
model replies well, and change nothing when it replies with junk (the fake's default)."""

from sqlmodel import Session

import config
from models.rag.journal_qa import engine as rag_engine


def ask(client, question, **kw):
    r = client.post("/v1/ask", json={"question": question, **kw})
    assert r.status_code == 200, r.text
    return r.json()


# ---------- query rewriting ----------

def test_rewrite_finds_entries_the_question_never_names(client, make, engine, ai):
    make(body="Atlas finally launched and the team celebrated", entry_date="2026-04-28")
    for i in range(5):
        make(body=f"How has the garden gone this year, tomatoes round {i}", entry_date="2026-07-01")
    question = "How has my job gone this year?"
    texts = lambda hits: " ".join(h.chunk.text for h in hits)  # noqa: E731
    with Session(engine) as s:
        assert "Atlas" not in texts(rag_engine.retrieve(s, question, top_k=3, rewrite=False))

    ai.json_replies["rewrite"] = {"queries": ["Atlas launch", "team celebrated launch"]}
    with Session(engine) as s:
        hits, queries = rag_engine.retrieve_with_queries(s, question, top_k=3, rewrite=True)
    assert queries == [question, "Atlas launch", "team celebrated launch"]
    assert "Atlas" in texts(hits)  # recall: it's now among what the model reads


def test_rewrite_keeps_question_first_and_drops_junk(ai):
    ai.json_replies["rewrite"] = {"queries": ["", "how has work gone?", 42, "promotion", "a", "b", "c"]}
    assert rag_engine.search_queries("How has work gone?", rewrite=True) == ["How has work gone?", "promotion", "a", "b"]
    ai.json_replies["rewrite"] = {"wrong": "shape"}
    assert rag_engine.search_queries("How has work gone?", rewrite=True) == ["How has work gone?"]


def test_ask_reports_the_queries_it_searched(client, make, ai, monkeypatch):
    monkeypatch.setattr(config, "QUERY_REWRITE", True)  # off by default
    make(body="walk")
    ai.json_replies["rewrite"] = {"queries": ["evening walk"]}
    assert ask(client, "did I walk?")["queries"] == ["did I walk?", "evening walk"]
