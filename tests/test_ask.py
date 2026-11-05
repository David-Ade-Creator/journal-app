def ask(client, question, **kw):
    r = client.post("/ask", json={"question": question, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def test_ask_with_no_entries(client):
    assert ask(client, "anything?")["sources"] == []


def test_ask_retrieves_most_similar_entry_and_marks_citation(client, make):
    make(body="Played tennis with Sam, my backhand is improving", entry_date="2026-10-01")
    make(body="Baked sourdough bread, the crust came out great", entry_date="2026-10-02")
    res = ask(client, "how is my tennis backhand", top_k=1)
    assert len(res["sources"]) == 1
    src = res["sources"][0]
    assert "tennis" in src["excerpt"] and src["cited"] is True and src["n"] == 1


def test_ask_date_filter(client, make, ai):
    make(body="tennis lesson", entry_date="2026-01-10")
    make(body="tennis match", entry_date="2026-06-10")
    res = ask(client, "tennis", from_date="2026-05-01")
    assert [s["entry_date"] for s in res["sources"]] == ["2026-06-10"]
    assert "2026-01-10" not in ai.last_user_prompt


def test_prompt_has_dates_and_numbered_excerpts(client, make, ai):
    make(title="Trip", body="Hiked the coast trail", entry_date="2026-08-15")
    ask(client, "hiking")
    assert '<excerpt n="1" date="2026-08-15" title="Trip">' in ai.last_user_prompt


def test_excerpts_are_in_date_order(client, make, ai):
    make(body="tennis final", entry_date="2026-09-01")
    make(body="tennis first lesson", entry_date="2026-01-01")
    ask(client, "tennis")
    assert ai.last_user_prompt.index("2026-01-01") < ai.last_user_prompt.index("2026-09-01")


def test_entry_saved_even_when_ai_down_then_indexed_on_ask(client, make, ai):
    ai.down = True
    entry = make(body="Swimming at the lake")
    assert entry["indexed_at"] is None
    assert client.post("/ask", json={"question": "swim"}).status_code == 503

    ai.down = False
    res = ask(client, "swimming lake")
    assert res["sources"][0]["entry_uuid"] == entry["uuid"]
    assert client.get(f"/entries/{entry['uuid']}").json()["indexed_at"] is not None


def test_edit_reindexes(client, make):
    entry = make(body="Studied guitar chords")
    client.patch(f"/entries/{entry['uuid']}", json={"body": "Practiced piano scales"})
    res = ask(client, "piano scales", top_k=1)
    assert "piano" in res["sources"][0]["excerpt"]


def test_delete_removes_from_search(client, make):
    keep = make(body="cycling to work")
    gone = make(body="cycling in the rain")
    client.delete(f"/entries/{gone['uuid']}")
    uuids = {s["entry_uuid"] for s in ask(client, "cycling")["sources"]}
    assert uuids == {keep["uuid"]}


def test_reindex_reembeds_everything(client, make):
    make(body="one")
    make(body="two")
    assert client.post("/reindex").json() == {"indexed": 2}


def test_citation_formats(client, make, ai):
    for i in range(4):
        make(body=f"walk number {i}", entry_date=f"2026-10-0{i + 1}")
    ai.reply = "First [1, 3]. Then [4][2]. Not a citation: [note]."
    cited = {s["n"] for s in ask(client, "walk")["sources"] if s["cited"]}
    assert cited == {1, 2, 3, 4}


# ---------- chunking ----------

from app.rag import chunk_text  # noqa: E402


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


def test_question_matches_the_right_chunk_of_a_long_entry(client, make):
    work = "Work meeting about the launch deadline and manager feedback. " * 9
    running = "Running intervals at the track, legs tired but pace improving. " * 9
    family = "Mom called about her knee surgery date at the hospital. " * 9
    make(body="\n\n".join([work, running, family]))

    res = ask(client, "mom knee surgery hospital", top_k=1)
    assert "knee surgery" in res["sources"][0]["excerpt"]
    assert "Work meeting" not in res["sources"][0]["excerpt"]


def test_editing_while_ai_down_never_leaves_old_text_searchable(client, make, ai):
    entry = make(body="Studied guitar chords")
    ai.down = True
    client.patch(f"/entries/{entry['uuid']}", json={"body": "Practiced piano scales"})
    ai.down = False
    excerpts = [s["excerpt"] for s in ask(client, "guitar chords")["sources"]]
    assert excerpts == ["Practiced piano scales"]


# ---------- vector maths ----------

import numpy as np  # noqa: E402

from app.rag import top_k_similar, unit  # noqa: E402


def test_unit_scales_to_length_one():
    assert np.isclose(np.linalg.norm(unit(np.array([3.0, 4.0]))), 1.0)
    assert np.array_equal(unit(np.zeros(3)), np.zeros(3))  # no divide-by-zero


def test_top_k_similar_returns_best_first():
    stored = [unit(np.array(v, dtype=np.float32)).tobytes() for v in ([1, 0], [0, 1], [1, 1])]
    hits = top_k_similar(unit(np.array([1, 0.1], dtype=np.float32)), stored, k=2)
    assert [i for i, _ in hits] == [0, 2]          # [1,0] closest, then [1,1]; [0,1] dropped
    assert hits[0][1] > hits[1][1] and np.isclose(hits[0][1], 0.995, atol=1e-3)
