"""The eval's own plumbing: metric maths, dataset consistency, and a full
retrieval run against the fake Ollama (so it can't silently rot)."""

from evals import run
from models.rag.journal_qa import citations


def test_recall_counts_expected_entries_in_first_k():
    hits = ["a", "b", "a", "c"]
    assert run.recall_at(hits, {"a", "c"}, k=1) == 0.5
    assert run.recall_at(hits, {"a", "c"}, k=4) == 1.0


def test_reciprocal_rank_dedupes_chunks_of_the_same_entry():
    assert run.reciprocal_rank(["x", "x", "a"], {"a"}) == 1 / 2  # entry rank 2, not chunk rank 3
    assert run.reciprocal_rank(["x"], {"a"}) == 0.0


def test_dataset_is_consistent():
    entries = run.load("journal.json")
    questions = run.load("questions.json")
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids))
    assert len({q["id"] for q in questions}) == len(questions)
    for q in questions:
        assert set(q["expected"]) <= set(ids), q["id"]
        assert bool(q["expected"]) == (q["type"] != "unanswerable"), q["id"]


def test_retrieval_eval_runs_end_to_end(ai):
    session, uuid_to_id = run.build_journal(run.load("journal.json"))
    rows = run.eval_retrieval(session, uuid_to_id, run.load("questions.json"))
    summary = run.summarise(rows, None)
    assert len(rows) == 23
    assert 0 < summary["recall@8"] <= 1 and 0 < summary["mrr"] <= 1


def test_quote_check_accepts_real_quotes_and_rejects_invented_ones():
    excerpts = "[1] 2026-09-03: Bought a car! A 2019 Honda Jazz in dark blue, 41,000 miles, £8,200."
    assert citations.quote_in("A 2019 Honda Jazz in dark blue", excerpts)
    assert citations.quote_in("2019 Honda Jazz, in dark-blue", excerpts)        # small copying slips
    assert not citations.quote_in("", excerpts)
    assert not citations.quote_in("She loves chasing laser pointers", excerpts)


def test_claim_numbers_must_appear_in_excerpts():
    excerpts = "[1] 2026-09-03: A 2019 Honda Jazz, £8,200."
    assert citations.supported("It cost £8,200", "A 2019 Honda Jazz, £8,200", excerpts)
    assert not citations.supported("It cost £9,500", "A 2019 Honda Jazz, £8,200", excerpts)
