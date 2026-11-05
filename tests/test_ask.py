from app.rag import chunk_text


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


def test_chunking_splits_long_entries_and_keeps_short_ones_whole():
    assert chunk_text("one para") == ["one para"]
    long = "\n\n".join(["Sentence number %d is here." % i * 20 for i in range(5)])
    chunks = chunk_text(long, max_chars=600)
    assert len(chunks) > 1 and all(len(c) <= 600 for c in chunks)
