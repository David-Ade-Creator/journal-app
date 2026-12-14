import json

from models.rag.journal_qa import llm


def events(response) -> list[tuple[str, object]]:
    """Parse a Server-Sent Events body into (event, data) pairs."""
    out = []
    for block in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


# ---------- streaming ----------

def test_stream_sends_sources_then_tokens_then_done(client, make, ai):
    make(body="Played tennis with Sam", entry_date="2026-10-01")
    ai.reply = "You played tennis with Sam [1]."
    r = client.post("/v1/ask/stream", json={"question": "tennis?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    evs = events(r)
    assert evs[0][0] == "sources" and evs[0][1][0]["cited"] is False
    tokens = [d["text"] for e, d in evs if e == "token"]
    assert len(tokens) > 1 and "".join(tokens) == ai.reply
    name, done = evs[-1]
    assert name == "done" and done["answer"] == ai.reply and done["sources"][0]["cited"] is True


def test_stream_with_no_entries(client):
    evs = events(client.post("/v1/ask/stream", json={"question": "anything?"}))
    assert evs == [("done", {"answer": "There are no journal entries to search yet.", "sources": [],
                             "queries": ["anything?"], "checks": None})]


def test_stream_reports_model_failure_mid_answer(client, make, monkeypatch):
    make(body="tennis")

    def breaks(system, user):
        yield "You played "
        raise llm.AIUnavailable("connection dropped")

    monkeypatch.setattr(llm, "chat_stream", breaks)
    evs = events(client.post("/v1/ask/stream", json={"question": "tennis?"}))
    assert evs[-1][0] == "error" and "connection dropped" in evs[-1][1]["detail"]


def test_stream_is_503_when_ollama_is_down_before_starting(client, make, ai):
    make(body="tennis")
    ai.down = True
    assert client.post("/v1/ask/stream", json={"question": "tennis?"}).status_code == 503


# ---------- feedback ----------

def test_feedback_is_saved_and_filtered(client):
    base = {"question": "How did I sleep?", "answer": "Badly [1].", "entry_uuids": ["abc"]}
    up = client.post("/v1/feedback", json={**base, "rating": 1})
    down = client.post("/v1/feedback", json={**base, "rating": -1, "comment": "missed August"})
    assert up.status_code == down.status_code == 201
    assert down.json()["comment"] == "missed August" and down.json()["entry_uuids"] == ["abc"]

    assert len(client.get("/v1/feedback").json()) == 2
    bad = client.get("/v1/feedback", params={"rating": -1}).json()
    assert [f["comment"] for f in bad] == ["missed August"]


def test_feedback_rating_must_be_up_or_down(client):
    r = client.post("/v1/feedback", json={"question": "q", "answer": "a", "rating": 0})
    assert r.status_code == 422
