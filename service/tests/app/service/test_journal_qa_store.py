"""Chunking and vector maths (models/rag/journal_qa/store.py)."""

import numpy as np

from models.rag.journal_qa.store import chunk_text, top_k_similar, unit


# ---------- chunking ----------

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

def test_unit_scales_to_length_one():
    assert np.isclose(np.linalg.norm(unit(np.array([3.0, 4.0]))), 1.0)
    assert np.array_equal(unit(np.zeros(3)), np.zeros(3))  # no divide-by-zero


def test_top_k_similar_returns_best_first():
    stored = [unit(np.array(v, dtype=np.float32)).tobytes() for v in ([1, 0], [0, 1], [1, 1])]
    hits = top_k_similar(unit(np.array([1, 0.1], dtype=np.float32)), stored, k=2)
    assert [i for i, _ in hits] == [0, 2]          # [1,0] closest, then [1,1]; [0,1] dropped
    assert hits[0][1] > hits[1][1] and np.isclose(hits[0][1], 0.995, atol=1e-3)
