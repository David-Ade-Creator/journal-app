"""Tiny CLI for the journal API (start the server first: uvicorn app.main:app).

  journal.py write [--title T] [--date YYYY-MM-DD]   # opens $EDITOR (or reads stdin)
  journal.py list [-n 10]
  journal.py ask "how has my sleep been?" [--from YYYY-MM-DD] [--to YYYY-MM-DD]
  journal.py delete <uuid>
"""

import argparse
import os
import subprocess
import sys
import tempfile

import httpx

API = os.getenv("JOURNAL_API", "http://127.0.0.1:8000")


def client() -> httpx.Client:
    return httpx.Client(base_url=API, timeout=300)


def read_body() -> str:
    if not sys.stdin.isatty():
        return sys.stdin.read()
    editor = os.getenv("EDITOR", "nano")
    with tempfile.NamedTemporaryFile("w+", suffix=".md", delete=False) as f:
        path = f.name
    subprocess.run([editor, path], check=True)
    with open(path) as f:
        body = f.read()
    os.unlink(path)
    return body


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--title")
    w.add_argument("--date")
    ls = sub.add_parser("list")
    ls.add_argument("-n", type=int, default=10)
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--from", dest="from_date")
    a.add_argument("--to", dest="to_date")
    d = sub.add_parser("delete")
    d.add_argument("uuid")
    args = p.parse_args()

    try:
        with client() as c:
            if args.cmd == "write":
                body = read_body().strip()
                if not body:
                    sys.exit("Empty entry, nothing saved.")
                payload = {"body": body, "title": args.title}
                if args.date:
                    payload["entry_date"] = args.date
                e = c.post("/entries", json=payload).raise_for_status().json()
                note = "" if e["indexed_at"] else " (not indexed yet: is Ollama running?)"
                print(f"Saved {e['entry_date']} {e['uuid']}{note}")
            elif args.cmd == "list":
                for e in c.get("/entries", params={"limit": args.n}).raise_for_status().json()["items"]:
                    first = e["body"].splitlines()[0][:70]
                    print(f"{e['entry_date']}  {e['uuid']}  {e['title'] or ''}  {first}")
            elif args.cmd == "ask":
                payload = {"question": args.question}
                if args.from_date:
                    payload["from_date"] = args.from_date
                if args.to_date:
                    payload["to_date"] = args.to_date
                res = c.post("/ask", json=payload).raise_for_status().json()
                print(res["answer"] + "\n")
                for s in res["sources"]:
                    if s["cited"]:
                        print(f"  [{s['n']}] {s['entry_date']} {s['title'] or ''}  {s['excerpt'][:80]}")
            elif args.cmd == "delete":
                c.delete(f"/entries/{args.uuid}").raise_for_status()
                print("Deleted.")
    except httpx.ConnectError:
        sys.exit(f"Can't reach the journal server at {API}. Start it: uvicorn app.main:app")
    except httpx.HTTPStatusError as e:
        sys.exit(f"{e.response.status_code}: {e.response.text}")


if __name__ == "__main__":
    main()
