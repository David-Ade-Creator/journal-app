"""The engine's extra steps: query rewriting, reranking and citation checking.
Each one must improve things when the model replies well, and change nothing when
it replies with junk (the fake's default)."""

from sqlmodel import Session

import config

from models.rag.journal_qa import citations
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


# ---------- reranking ----------

def test_rerank_orders_by_model_scores(client, make, engine, ai):
    for word in ("alpha", "beta", "gamma"):
        make(body=f"tennis {word}")
    with Session(engine) as s:
        before = [h.chunk.text for h in rag_engine.retrieve(s, "tennis", top_k=3, rerank_hits=False)]
        # give the last shortlisted chunk the best score; leave the first unscored
        ai.json_replies["rerank"] = {"3": 9, "2": 4}
        after = [h.chunk.text for h in rag_engine.retrieve(s, "tennis", top_k=3, rerank_hits=True)]
    assert after == [before[2], before[1], before[0]]


def test_rerank_shortlists_more_than_top_k(client, make, engine, ai):
    for i in range(12):
        make(body=f"tennis match {i}")
    ai.json_replies["rerank"] = {}
    with Session(engine) as s:
        rag_engine.retrieve(s, "tennis", top_k=2, rerank_hits=True)
    title, user = ai.json_calls[-1]
    assert title == "rerank" and "[12]" in user  # the model saw all 12, not just 2


def test_rerank_uses_its_own_model(client, make, engine, ai, monkeypatch):
    monkeypatch.setattr(config, "RERANK_MODEL", "small-reranker")
    for word in ("alpha", "beta"):
        make(body=f"tennis {word}")
    with Session(engine) as s:
        rag_engine.retrieve(s, "tennis", rerank_hits=True)
    assert ai.json_calls[-1][0] == "rerank" and ai.json_models[-1] == "small-reranker"


def test_rerank_junk_keeps_search_order(client, make, engine, ai):
    for word in ("alpha", "beta"):
        make(body=f"tennis {word}")
    with Session(engine) as s:
        plain = [h.chunk.id for h in rag_engine.retrieve(s, "tennis", rerank_hits=False)]
        ai.json_replies["rerank"] = {"1": "nonsense", "2": True}
        assert [h.chunk.id for h in rag_engine.retrieve(s, "tennis", rerank_hits=True)] == plain


# ---------- citation checking ----------

def test_cited_sentences_are_exact_and_rejoin_stray_citations():
    answer = "You adopted Biscuit [1]. She ate a hair tie. [2]\n- It cost £240 [2]\nNo citation here."
    assert citations.cited_sentences(answer) == ["You adopted Biscuit [1].", "She ate a hair tie. [2]", "- It cost £240 [2]"]


def test_citation_check_flags_wrong_numbers_and_missing_excerpts(client, make, ai):
    make(body="Biscuit swallowed a hair tie. The vet cost £240.", entry_date="2026-04-06")
    ai.reply = "Biscuit swallowed a hair tie [1]. The vet cost £500 [1]. You were scared [7]."
    ai.json_replies["citation_check"] = {
        "1": "Biscuit swallowed a hair tie",
        "2": "The vet cost £240",              # real quote, but £500 isn't in it
        "3": "Biscuit swallowed a hair tie",   # cites an excerpt that doesn't exist
    }
    checks = ask(client, "what happened with the vet?")["checks"]
    assert [(c["sentence"], c["supported"]) for c in checks] == [
        ("Biscuit swallowed a hair tie [1].", True),
        ("The vet cost £500 [1].", False),
        ("You were scared [7].", False),
    ]


def test_citation_check_skips_refusals_and_reports_failures(client, make, ai):
    make(body="walk")
    ai.reply = "I couldn't find anything about that in your journal."
    assert ask(client, "japan?")["checks"] == []
    ai.reply = "You walked [1]."  # check reply missing -> None, not a crash
    assert ask(client, "walk?")["checks"] is None
