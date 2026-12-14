"""The search index (store.py): keyword + vector, fused, kept in step with chunks."""

from sqlmodel import Session, func, select

import config
from models.rag.journal_qa import engine as rag_engine, store
from models.chunk import Chunk


def ask(client, question, **kw):
    r = client.post("/v1/ask", json={"question": question, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def index_sizes(engine) -> tuple[int, int, int]:
    with Session(engine) as s:
        chunks = s.exec(select(func.count()).select_from(Chunk)).one()
        fts = store.sql(s, "SELECT count(*) FROM chunk_fts").scalar()
        vec = store.sql(s, "SELECT count(*) FROM chunk_vec").scalar() if store.has_vectors(s) else 0
    return chunks, fts, vec


# ---------- pure functions ----------

def test_fuse_prefers_chunks_ranked_well_by_both():
    vector = [1, 2, 3]
    keyword = [3, 4, 1]
    assert store.fuse(vector, keyword)[:2] == [1, 3]  # in both lists beats top of one
    assert set(store.fuse(vector, keyword)) == {1, 2, 3, 4}


def test_fts_query_keeps_meaningful_words_quoted():
    assert store.fts_query("What did Tomasz say about my review?") == '"tomasz" OR "say" OR "review"'
    assert store.fts_query('"NEAR( OR *') is None or "NEAR" not in store.fts_query('"NEAR( OR *')  # no FTS syntax leaks
    assert store.fts_query("what did I do?") is None  # only stopwords: skip keyword search


# ---------- retrieval ----------

def test_keyword_search_stems(client, make, engine):
    make(body="Went running along the river this morning")
    make(body="Baked sourdough bread")
    with Session(engine) as s:
        hits = rag_engine.retrieve(s, "how often do I run?", top_k=1, mode="keyword")
    assert "running" in hits[0].chunk.text  # porter stemmer: run ~ running


def test_vector_date_filter_applies_before_k(client, make, engine):
    for day in range(1, 10):
        make(body=f"tennis match number {day}", entry_date=f"2026-01-0{day}")
    make(body="tennis final", entry_date="2026-06-01")
    with Session(engine) as s:
        hits = rag_engine.retrieve(s, "tennis", top_k=3, from_date="2026-05-01", mode="vector")
    assert [h.entry.entry_date.isoformat() for h in hits] == ["2026-06-01"]


def test_hybrid_finds_keyword_only_match(client, make, monkeypatch):
    monkeypatch.setattr(config, "SEARCH_MODE", "hybrid")
    make(body="Gareth said the strength work is paying off", entry_date="2026-05-01")
    for i in range(10):
        make(body=f"long walk in the hills number {i}", entry_date="2026-06-01")
    res = ask(client, "what did Gareth tell me", top_k=3)
    assert any("Gareth" in s["excerpt"] for s in res["sources"])


def test_retrieve_rejects_unknown_mode(client, engine):
    with Session(engine) as s:
        try:
            rag_engine.retrieve(s, "anything", mode="fuzzy")
        except ValueError:
            return
    raise AssertionError("expected ValueError")


# ---------- index stays in step with the chunk table ----------

def test_edit_and_delete_keep_index_in_step(client, make, engine):
    long = "\n\n".join([("Paragraph about topic %d. " % i) + "word " * 150 for i in range(3)])
    entry = make(body=long)
    chunks, fts, vec = index_sizes(engine)
    assert chunks > 1 and chunks == fts == vec

    client.patch(f"/v1/entries/{entry['uuid']}", json={"body": "short now"})
    assert index_sizes(engine) == (1, 1, 1)

    client.delete(f"/v1/entries/{entry['uuid']}")
    assert index_sizes(engine) == (0, 0, 0)


def test_reindex_rebuilds_index(client, make, engine):
    make(body="one")
    make(body="two")
    client.post("/v1/reindex")
    assert index_sizes(engine) == (2, 2, 2)


def test_stale_index_is_rebuilt_from_chunks_without_reembedding(client, make, engine, ai):
    make(body="Biscuit swallowed a hair tie")
    with Session(engine) as s:  # simulate a database from before the index existed
        store.sql(s, "DROP TABLE chunk_fts")
        store.sql(s, "DROP TABLE chunk_vec")
        s.commit()
    ai.down = True  # proves no embedding calls are needed
    with Session(engine) as s:
        store.rebuild_if_stale(s)
        s.commit()
    assert index_sizes(engine) == (1, 1, 1)
    ai.down = False
    assert "hair tie" in ask(client, "Biscuit hair tie", top_k=1)["sources"][0]["excerpt"]


# ---------- chunking ----------

from models.rag.journal_qa.store import chunk_text  # noqa: E402


def test_short_entry_is_one_chunk():
    assert chunk_text("Went for a walk.\n\nThen made tea.") == ["Went for a walk.\n\nThen made tea."]


def test_long_entry_is_packed_into_chunks_under_the_limit():
    paragraphs = [f"Paragraph {i}. " + "word " * 100 for i in range(6)]  # ~515 chars each
    chunks = chunk_text("\n\n".join(paragraphs), max_chars=1200)
    assert len(chunks) == 3  # two paragraphs fit per chunk
    assert all(len(c) <= 1200 for c in chunks)
    assert chunks[0].startswith("Paragraph 0") and "Paragraph 1" in chunks[0]


def test_huge_paragraph_is_split_at_sentence_ends():
    chunks = chunk_text("This is one sentence. " * 100, max_chars=500)
    assert len(chunks) > 1
    assert all(len(c) <= 500 and c.endswith(".") for c in chunks)


# ---------- vector maths ----------

import numpy as np  # noqa: E402

from models.rag.journal_qa.store import unit  # noqa: E402


def test_unit_scales_to_length_one():
    assert np.isclose(np.linalg.norm(unit(np.array([3.0, 4.0]))), 1.0)
    assert np.array_equal(unit(np.zeros(3)), np.zeros(3))  # no divide-by-zero
