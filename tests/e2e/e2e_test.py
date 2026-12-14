"""End-to-end test: real uvicorn server + real Ollama models + a throwaway DB.

    make e2e      (or: .venv/bin/python tests/e2e/e2e_test.py)

Never touches your real journal.db. Exits non-zero on any failure.
"""

import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
SERVICE = ROOT / "service"
sys.path.insert(0, str(SERVICE / "app"))
from config import CHAT_MODEL, EMBED_MODEL, OLLAMA_URL, RERANK_MODEL  # noqa: E402

ENTRIES = [
    ("run1", "2026-03-02", "First run", "Went for my first run in years. Managed 2km before I had to walk. Legs are jelly but I feel proud."),
    ("spanish", "2026-03-10", None, "Signed up for Spanish classes on Tuesday evenings. Nervous because I haven't studied a language since school."),
    ("mom", "2026-04-14", "Mom's birthday", "Took mom to the Italian place on Main St for her 60th birthday. Gave her the photo album I made. She cried a little and said it was her favourite gift."),
    ("work", "2026-05-06", None, "Rough week at work. The product launch slipped again and I stayed late three nights. Feeling burnt out and short-tempered."),
    ("run2", "2026-06-20", "10k!", "Ran my first 10k without stopping, 58 minutes. Three months ago I couldn't do 2km."),
    ("garden", "2026-07-04", None, "Spent the afternoon in the garden. The tomatoes are finally ripening and the basil has gone wild."),
    ("sleep", "2026-08-11", None, "Started putting my phone in the kitchen at night. Sleeping much better, falling asleep in about 15 minutes instead of an hour."),
    # Long, three unrelated topics -> several chunks. Only the dentist part should be used below.
    ("long", "2026-05-20", "Busy Saturday", "\n\n".join([
        "Spent the whole morning on the bathroom renovation. We finally pulled up the old lino and found the original floorboards underneath, which are in surprisingly good shape apart from one water-stained patch by the bath. "
        "We argued for a while about whether to sand and varnish them or just tile over everything. I want to keep the boards because they have so much character, but tiling would be easier to keep clean. "
        "In the end we agreed to get a quote from a carpenter before deciding anything.",
        "In the afternoon I tried baking sourdough again with the starter Priya gave me last month. This time I let the dough prove overnight in the fridge and scored it properly with a razor blade before it went in. "
        "The crust came out dark and crackly and the crumb was much more open than my last three attempts, which were dense bricks. "
        "Next time I want to try adding some rye flour and maybe a handful of toasted seeds to the dough.",
        "Had my dentist check-up at four. Dr Okafor said the filling on my lower left molar is cracked and needs replacing within the next couple of months, otherwise it could turn into a root canal. "
        "She also told me I'm brushing too hard and recommended switching to a soft-bristled electric toothbrush. "
        "I booked the filling appointment for the 9th of June and set a reminder so I don't forget.",
    ])),
]

failures: list[str] = []


def check(ok: bool, label: str) -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    if not ok:
        failures.append(label)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def preflight() -> None:
    try:
        tags = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5).json()
    except httpx.HTTPError:
        sys.exit(f"Ollama isn't reachable at {OLLAMA_URL}. Start it: brew services start ollama")
    have = {m["name"].removesuffix(":latest") for m in tags["models"]}
    missing = [m for m in (EMBED_MODEL, CHAT_MODEL, RERANK_MODEL) if m.removesuffix(":latest") not in have]
    if missing:
        sys.exit(f"Missing Ollama models: {missing}. Run: ollama pull <model>")


def ask(c: httpx.Client, question: str, **kw) -> dict:
    t = time.time()
    r = c.post("/v1/ask", json={"question": question, **kw}, timeout=300)
    r.raise_for_status()
    res = r.json()
    print(f"\n  Q: {question}  ({time.time() - t:.1f}s)")
    print("  A: " + res["answer"].replace("\n", "\n     "))
    return res


def keys_for(res: dict, uuid_to_key: dict, cited_only: bool) -> set[str]:
    return {uuid_to_key.get(s["entry_uuid"], "?") for s in res["sources"] if s["cited"] or not cited_only}


def main() -> None:
    preflight()
    tmp = tempfile.mkdtemp(prefix="journal-e2e-")
    port = free_port()
    env = {**os.environ, "JOURNAL_DATABASE_URL": f"sqlite:///{tmp}/e2e.db"}
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--app-dir", "app", "--port", str(port)],
        cwd=SERVICE, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(50):
            try:
                httpx.get(f"{base}/docs", timeout=1)
                break
            except httpx.HTTPError:
                time.sleep(0.2)
        else:
            sys.exit("Server didn't start:\n" + server.stderr.read().decode())

        with httpx.Client(base_url=base) as c:
            print(f"Server on {base}, embed={EMBED_MODEL}, chat={CHAT_MODEL}, rerank={RERANK_MODEL}\n")
            print("CRUD + indexing")
            uuid_to_key, key_to_uuid = {}, {}
            for key, day, title, body in ENTRIES:
                r = c.post("/v1/entries", json={"entry_date": day, "title": title, "body": body}, timeout=120)
                check(r.status_code == 201 and r.json()["indexed_at"] is not None, f"create + embed '{key}'")
                uuid_to_key[r.json()["uuid"]] = key
                key_to_uuid[key] = r.json()["uuid"]
            listed = c.get("/v1/entries", params={"limit": 100}).json()
            check(listed["total"] == len(ENTRIES), "list returns every entry")
            check(listed["items"][0]["entry_date"] == "2026-08-11", "list is newest first")

            print("\nQuestions answered from the right entries")
            cases = [
                ("What did I do for my mom's birthday?", {"mom"}),
                ("How has my running progressed over time?", {"run1", "run2"}),
                ("When did I start learning Spanish?", {"spanish"}),
                ("Has anything helped me sleep better?", {"sleep"}),
            ]
            for question, expected in cases:
                res = ask(c, question)
                retrieved_top = {uuid_to_key[s["entry_uuid"]] for s in sorted(res["sources"], key=lambda s: -s["score"])[:3]}
                check(expected <= retrieved_top, f"retrieval: {sorted(expected)} in top 3 matches")
                cited = keys_for(res, uuid_to_key, cited_only=True)
                check(bool(expected & cited), f"answer cites {sorted(expected)} (cited: {sorted(cited)})")

            print("\nChunking: a long entry contributes only its relevant part")
            res = ask(c, "What did the dentist say about my teeth?")
            top = max(res["sources"], key=lambda s: s["score"])
            check(uuid_to_key[top["entry_uuid"]] == "long", "best match is the long entry")
            check("dentist" in top["excerpt"].lower() and "floorboards" not in top["excerpt"].lower(),
                  "its excerpt is the dentist chunk, not the whole entry")
            check("long" in keys_for(res, uuid_to_key, cited_only=True), "answer cites it")
            check(any(w in res["answer"].lower() for w in ("filling", "toothbrush", "molar")), "answer uses the dentist details")

            print("\nDoesn't make things up")
            res = ask(c, "What happened on my trip to Japan?")
            lowered = res["answer"].lower().replace("’", "'")
            declines = ("couldn't find", "could not find", "didn't mention", "did not mention", "didn't write",
                        "did not write", "no mention", "not mention", "don't see", "no entries", "nothing about",
                        "no information", "no record")
            check(any(p in lowered for p in declines), "says it couldn't find a Japan trip")
            check(not keys_for(res, uuid_to_key, cited_only=True), "and cites no entries")

            print("\nDate filter")
            res = ask(c, "How was I feeling?", from_date="2026-07-01")
            dates = {s["entry_date"] for s in res["sources"]}
            check(bool(dates) and min(dates) >= "2026-07-01", f"only entries after 2026-07-01 used ({sorted(dates)})")

            print("\nEditing re-indexes")
            r = c.patch(f"/v1/entries/{key_to_uuid['garden']}", json={"body": "Spent the afternoon repainting the fence bright blue. Took four hours."}, timeout=120)
            check(r.status_code == 200 and r.json()["indexed_at"] is not None, "patch + re-embed")
            res = ask(c, "What colour did I paint the fence?")
            check("blue" in res["answer"].lower(), "answer uses the edited text")
            check("tomato" not in res["answer"].lower(), "old text is gone from answers")

            print("\nDeleting removes it from answers")
            check(c.delete(f"/v1/entries/{key_to_uuid['mom']}").status_code == 204, "delete")
            res = ask(c, "What did I do for my mom's birthday?")
            check(key_to_uuid["mom"] not in {s["entry_uuid"] for s in res["sources"]}, "deleted entry never retrieved")
            check(c.get(f"/v1/entries/{key_to_uuid['mom']}").status_code == 404, "deleted entry 404s")
    finally:
        server.terminate()
        server.wait(timeout=10)

    print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILED:\n  - " + "\n  - ".join(failures)))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
