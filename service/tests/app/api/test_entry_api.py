def test_create_and_get(client, make):
    entry = make(title="Sunday", entry_date="2026-11-01")
    r = client.get(f"/v1/entries/{entry['uuid']}")
    assert r.status_code == 200
    assert r.json()["title"] == "Sunday"
    assert r.json()["entry_date"] == "2026-11-01"
    assert r.json()["indexed_at"] is not None


def test_create_rejects_empty_body(client):
    assert client.post("/v1/entries", json={"body": ""}).status_code == 422


def test_list_newest_first_with_pagination(client, make):
    make(entry_date="2026-11-01")
    make(entry_date="2026-11-03")
    make(entry_date="2026-11-02")
    body = client.get("/v1/entries", params={"limit": 2}).json()
    assert body["total"] == 3
    assert [e["entry_date"] for e in body["items"]] == ["2026-11-03", "2026-11-02"]


def test_list_filters(client, make):
    make(body="Felt anxious about work", entry_date="2026-10-01")
    make(body="Great dinner with friends", entry_date="2026-11-01")
    assert client.get("/v1/entries", params={"q": "ANXIOUS"}).json()["total"] == 1
    r = client.get("/v1/entries", params={"from_date": "2026-10-15"}).json()
    assert r["total"] == 1 and "dinner" in r["items"][0]["body"]


def test_patch_updates_only_given_fields(client, make):
    entry = make(title="Old")
    r = client.patch(f"/v1/entries/{entry['uuid']}", json={"title": "New"})
    assert r.status_code == 200
    assert r.json()["title"] == "New"
    assert r.json()["body"] == entry["body"]
    assert r.json()["updated_at"] >= entry["updated_at"]


def test_patch_rejects_null_body(client, make):
    entry = make()
    assert client.patch(f"/v1/entries/{entry['uuid']}", json={"body": None}).status_code == 422


def test_delete(client, make):
    entry = make()
    assert client.delete(f"/v1/entries/{entry['uuid']}").status_code == 204
    assert client.get(f"/v1/entries/{entry['uuid']}").status_code == 404


def test_missing_entry_404s(client):
    missing = "00000000-0000-0000-0000-000000000000"
    assert client.get(f"/v1/entries/{missing}").status_code == 404
    assert client.patch(f"/v1/entries/{missing}", json={"title": "x"}).status_code == 404
    assert client.delete(f"/v1/entries/{missing}").status_code == 404


def test_web_ui_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert 'id="ask-form"' in r.text
