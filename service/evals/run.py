"""Measure how well the journal finds and answers things.

    make eval                        # retrieval only (run from service/)
    make eval-answers                # + generate answers and grade them (several minutes)
    python -m evals.run --no-rerank --no-rewrite   # switch features off to measure them

Builds a throwaway in-memory journal from evals/journal.json (a made-up person's
year), asks every question in evals/questions.json, scores the results, saves them
to evals/results/ and compares with the previous run. Never touches journal.db.

Retrieval: did the right entries come back?          (no chat model needed)
Answers:   is the answer right, grounded and cited?  (chat model answers, judge model grades
           each key point; judge_checks.json measures whether the judge itself can be trusted)
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

from sqlmodel import Session
from sqlmodel.pool import StaticPool

import config
from config import init_db, make_engine
from models.entry import Entry
from models.rag.journal_qa import citations, engine, llm, prompt, store

HERE = Path(__file__).parent
RESULTS = HERE / "results"
# Pinned, not config.CHAT_MODEL: change the judge and every score moves, even if the app didn't.
JUDGE_MODEL = os.getenv("JOURNAL_JUDGE_MODEL", "qwen2.5:14b")
TOP_K = 8                # same default as /ask
KS = (1, 3, 5, 8)        # recall is reported at each of these cut-offs
RANK_DEPTH = 30          # how far down we look when computing MRR


# ---------- data ----------

def load(name: str) -> list[dict]:
    return json.loads((HERE / name).read_text())


def build_journal(entries: list[dict]) -> tuple[Session, dict]:
    """In-memory DB with every entry indexed. Returns (session, entry uuid -> journal id)."""
    engine = make_engine("sqlite://", poolclass=StaticPool)
    init_db(engine)
    session = Session(engine)
    uuid_to_id = {}
    for e in entries:
        entry = Entry(title=e["title"], body=e["body"], entry_date=date.fromisoformat(e["date"]))
        session.add(entry)
        session.commit()
        store.index(session, entry)
        uuid_to_id[entry.uuid] = e["id"]
    return session, uuid_to_id


def dates(q: dict) -> dict:
    return {k: date.fromisoformat(q[k]) for k in ("from_date", "to_date") if k in q}


# ---------- retrieval metrics (pure functions) ----------

def ranked_entries(hit_ids: list[str]) -> list[str]:
    """Chunk hits -> entries in the order they first appear (an entry can have several chunks)."""
    return list(dict.fromkeys(hit_ids))


def recall_at(hit_ids: list[str], expected: set[str], k: int) -> float:
    """Share of the expected entries found in the first k chunks."""
    return len(expected & set(hit_ids[:k])) / len(expected)


def reciprocal_rank(hit_ids: list[str], expected: set[str]) -> float:
    """1 / rank of the first expected entry (1.0 = it was the top match, 0 = not found)."""
    for rank, entry_id in enumerate(ranked_entries(hit_ids), start=1):
        if entry_id in expected:
            return 1 / rank
    return 0.0


def eval_retrieval(session: Session, uuid_to_id: dict, questions: list[dict]) -> list[dict]:
    rows = []
    for q in questions:
        if not q["expected"]:
            continue  # unanswerable: nothing to find
        t = time.time()
        hits = engine.retrieve(session, q["question"], RANK_DEPTH, **dates(q))
        seconds = time.time() - t
        hit_ids = [uuid_to_id[h.entry.uuid] for h in hits]
        expected = set(q["expected"])
        rows.append({
            "id": q["id"],
            "type": q["type"],
            "seconds": round(seconds, 2),
            **{f"recall@{k}": recall_at(hit_ids, expected, k) for k in KS},
            "rr": reciprocal_rank(hit_ids, expected),
            "missed": sorted(expected - set(hit_ids[:TOP_K])),
            "top": ranked_entries(hit_ids[:TOP_K]),
        })
    return rows


# ---------- answer grading ----------

JUDGE_PROMPT = """\
You grade an AI assistant's answer to a question about someone's personal journal.
Be strict. You are checking facts, not tone or style.

You get: the question, a list of key points a correct answer must contain, the journal
excerpts the assistant was shown, and the assistant's answer.

Return JSON with exactly these keys:
- "points": one object per key point, in order, each {"point": "<the key point>",
  "status": "covered" | "missing" | "contradicted"}.
  "covered" = the answer clearly states it. "missing" = the answer doesn't say it, or is
  vague or unsure about it. "contradicted" = the answer says something incompatible with it,
  including saying it didn't happen or isn't mentioned.
- "claims": every factual claim the answer makes (events, dates, names, numbers, feelings,
  what the user did or is doing), each {"claim": "<the claim>", "quote": "<the exact words
  from the excerpts that state it>"}. Copy the quote word for word. If no excerpt states
  the claim, use an empty quote "". Saying something is NOT in the journal is not a
  claim: leave it out.
- "refused": true if the assistant said it couldn't find the information.
"""


# Ollama constrains the output to this shape, so small models can't improvise the format.
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "points": {"type": "array", "items": {
            "type": "object",
            "properties": {"point": {"type": "string"},
                           "status": {"type": "string", "enum": ["covered", "missing", "contradicted"]}},
            "required": ["point", "status"],
        }},
        "claims": {"type": "array", "items": {
            "type": "object",
            "properties": {"claim": {"type": "string"}, "quote": {"type": "string"}},
            "required": ["claim", "quote"],
        }},
        "refused": {"type": "boolean"},
    },
    "required": ["points", "claims", "refused"],
}


def judge(question: str, key_points: list[str], excerpts: str, answer: str) -> dict | None:
    """Itemised verdict from the judge model, or None if it returned unusable JSON."""
    points = "\n".join(f"- {p}" for p in key_points) or "- (none: the journal does not answer this)"
    request = {
        "model": JUDGE_MODEL,
        "stream": False,
        "format": JUDGE_SCHEMA,
        # num_predict caps the output: constrained decoding can make a small model
        # repeat itself forever (e.g. an endless "unsupported" list).
        "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 1024},
        "messages": [
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": (
                f"<question>{question}</question>\n<key_points>\n{points}\n</key_points>\n"
                f"<excerpts>\n{excerpts}\n</excerpts>\n<answer>{answer}</answer>"
            )},
        ],
    }
    try:
        data = llm.ollama("/api/chat", request)
        v = json.loads(data["message"]["content"])
        statuses = [p["status"] for p in v["points"]]
        assert len(statuses) == len(key_points) and set(statuses) <= {"covered", "missing", "contradicted"}
        unsupported = [c["claim"] for c in v["claims"] if not citations.supported(c["claim"], c["quote"], excerpts)]
        return {"statuses": statuses, "unsupported": unsupported, "refused": bool(v["refused"])}
    except (llm.AIUnavailable, json.JSONDecodeError, KeyError, TypeError, AssertionError):
        return None


def score(verdict: dict | None) -> dict:
    """Turn the judge's itemised verdict into numbers. The arithmetic is ours, not the model's."""
    if verdict is None:
        return {"correct": None, "faithful": None, "refused": None, "judge_failed": True}
    st = verdict["statuses"]
    correct = 0.0 if "contradicted" in st else (st.count("covered") / len(st) if st else None)
    return {"correct": correct, "faithful": not verdict["unsupported"], "refused": verdict["refused"],
            "unsupported": verdict["unsupported"], "statuses": st}


def eval_answers(session: Session, uuid_to_id: dict, questions: list[dict]) -> list[dict]:
    rows = []
    for q in questions:
        t = time.time()
        hits = engine.retrieve(session, q["question"], TOP_K, **dates(q))
        res = engine.answer(q["question"], hits)
        seconds = time.time() - t
        excerpts = "\n\n".join(
            f"[{n}] {h.entry.entry_date}: {h.chunk.text}" for n, h in enumerate(engine.in_prompt_order(hits), start=1)
        )
        key_points = q.get("key_points") or ["Says the journal doesn't mention this"]
        graded = score(judge(q["question"], key_points, excerpts, res.answer))
        graded["refused"] = prompt.NOT_FOUND in res.answer  # deterministic, the judge misreads rewordings
        cited = {uuid_to_id[s.entry_uuid] for s in res.sources if s.cited}
        answerable = bool(q["expected"])
        rows.append({
            "id": q["id"],
            "type": q["type"],
            "answer": res.answer,
            "seconds": round(seconds, 1),
            **graded,
            # Deterministic checks, no judge involved:
            "cites_expected": bool(cited & set(q["expected"])) if answerable else None,
            "cites_nothing": not cited,
            # The app's own citation checker (None = off or its reply was unusable):
            "checker_flags": None if res.checks is None else sum(not c.supported for c in res.checks),
        })
        print(f"  {q['id']:<20} correct={graded['correct']!s:<6} faithful={graded['faithful']!s:<5} ({seconds:.0f}s)")
    return rows


def check_judge() -> dict:
    """Grade hand-labelled answers (evals/judge_checks.json) and report how often the
    judge agrees with the human label. If this is low, the answer scores mean little."""
    cases = load("judge_checks.json")
    agree = {"correct": 0, "faithful": 0}
    for c in cases:
        got = score(judge(c["question"], c["key_points"], c["excerpts"], c["answer"]))
        ok_correct = got["correct"] is not None and abs(got["correct"] - c["correct"]) <= 0.25
        ok_faithful = got["faithful"] == c["faithful"]
        agree["correct"] += ok_correct
        agree["faithful"] += ok_faithful
        flag = "" if ok_correct and ok_faithful else "   <-- disagrees"
        print(f"  {c['id']:<24} correct {got['correct']!s:<5} (human {c['correct']})  "
              f"faithful {got['faithful']!s:<5} (human {c['faithful']}){flag}")
    return {f"judge_agrees_{k}": round(v / len(cases), 3) for k, v in agree.items()}


# ---------- summary, saving, comparing ----------

def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def summarise(retrieval: list[dict], answers: list[dict] | None) -> dict:
    s = {f"recall@{k}": mean(r[f"recall@{k}"] for r in retrieval) for k in KS}
    s["mrr"] = mean(r["rr"] for r in retrieval)
    s["seconds_per_retrieval"] = mean(r.get("seconds") for r in retrieval)
    if answers:
        ok = [a for a in answers if a["type"] != "unanswerable"]
        no = [a for a in answers if a["type"] == "unanswerable"]
        s["correct"] = mean(a["correct"] for a in ok)
        s["faithful"] = mean(a["faithful"] for a in answers)
        s["cites_expected"] = mean(a["cites_expected"] for a in ok)
        s["refuses_unanswerable"] = mean(a["refused"] and a["cites_nothing"] for a in no)
        s["false_refusals"] = mean(a["refused"] for a in ok)
        s["seconds_per_answer"] = mean(a["seconds"] for a in answers)
        s["judge_failures"] = sum(1 for a in answers if a.get("judge_failed"))
        checked = [a for a in answers if a["checker_flags"] is not None]
        if checked:
            # Share of answers the citation checker flagged, and how often it reaches the
            # same verdict as the judge ("no flags" == "faithful").
            s["checker_flagged"] = mean(a["checker_flags"] > 0 for a in checked)
            s["checker_agrees_judge"] = mean(
                (a["checker_flags"] == 0) == a["faithful"] for a in checked if a["faithful"] is not None)
    return s


def git_version() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", "app"]) != 0
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_config() -> dict:
    return {
        "git": git_version(),
        "embed_model": config.EMBED_MODEL,
        "chat_model": config.CHAT_MODEL,
        "judge_model": JUDGE_MODEL,
        "search": config.SEARCH_MODE,
        "query_rewrite": config.QUERY_REWRITE,
        "rerank": config.RERANK,
        "rerank_model": config.RERANK_MODEL,
        "citation_check": config.CITATION_CHECK,
        "top_k": TOP_K,
        "max_chunk_chars": config.MAX_CHUNK_CHARS,
        "prompt_sha": hashlib.sha256(prompt.ANSWER_PROMPT.encode()).hexdigest()[:8],
    }


def previous(mode: str) -> dict | None:
    runs = sorted(RESULTS.glob(f"*-{mode}.json"))
    return json.loads(runs[-1].read_text()) if runs else None


def print_report(summary: dict, retrieval: list[dict], before: dict | None) -> None:
    print("\nMisses (expected entries not in the top 8):")
    misses = [r for r in retrieval if r["missed"]]
    for r in misses:
        print(f"  {r['id']:<20} missed {r['missed']}")
    if not misses:
        print("  none")

    print(f"\n{'metric':<22}{'now':>8}{'before':>9}")
    old = (before or {}).get("summary", {})
    for name, value in summary.items():
        was = old.get(name)
        delta = f"  {value - was:+.3f}" if value is not None and was is not None and value != was else ""
        print(f"{name:<22}{value!s:>8}{was if was is not None else '-':>9}{delta}")
    if before:
        print(f"(before = {before['run']}, {before['config']['git']})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answers", action="store_true", help="also generate and grade answers (slow)")
    parser.add_argument("--search", choices=["hybrid", "vector", "keyword"], help="override JOURNAL_SEARCH")
    flag = argparse.BooleanOptionalAction
    parser.add_argument("--rewrite", action=flag, help="query rewriting (default: JOURNAL_QUERY_REWRITE)")
    parser.add_argument("--rerank", action=flag, help="LLM reranking (default: JOURNAL_RERANK)")
    parser.add_argument("--rerank-model", help="model for reranking (default: JOURNAL_RERANK_MODEL or the chat model)")
    parser.add_argument("--check", action=flag, help="citation checking (default: JOURNAL_CITATION_CHECK)")
    parser.add_argument("--no-save", action="store_true", help="don't write a results file")
    args = parser.parse_args()
    mode = "answers" if args.answers else "retrieval"
    if args.search:
        config.SEARCH_MODE = args.search
    if args.rerank_model:
        config.RERANK_MODEL = args.rerank_model
    for arg, name in (("rewrite", "QUERY_REWRITE"), ("rerank", "RERANK"), ("check", "CITATION_CHECK")):
        if getattr(args, arg) is not None:
            setattr(config, name, getattr(args, arg))

    questions = load("questions.json")
    cfg = run_config()
    print(f"Indexing {len(load('journal.json'))} entries with {cfg['embed_model']}...")
    try:
        session, uuid_to_id = build_journal(load("journal.json"))
        print(f"Retrieval: {sum(1 for q in questions if q['expected'])} questions")
        retrieval = eval_retrieval(session, uuid_to_id, questions)
        answers = None
        if args.answers:
            print(f"Answers: {len(questions)} questions, chat={cfg['chat_model']}, judge={cfg['judge_model']}")
            answers = eval_answers(session, uuid_to_id, questions)
    except llm.AIUnavailable as e:
        sys.exit(f"{e}\nIs Ollama running? brew services start ollama")

    summary = summarise(retrieval, answers)
    if args.answers:
        print("\nJudge calibration (hand-graded answers):")
        summary |= check_judge()
    before = previous(mode)
    print_report(summary, retrieval, before)

    if not args.no_save:
        run = datetime.now().strftime("%Y%m%d-%H%M%S")
        RESULTS.mkdir(exist_ok=True)
        path = RESULTS / f"{run}-{mode}.json"
        path.write_text(json.dumps(
            {"run": run, "config": cfg, "summary": summary, "retrieval": retrieval, "answers": answers},
            indent=2, default=str,
        ))
        print(f"\nSaved {path.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
