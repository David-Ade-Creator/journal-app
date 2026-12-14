"""The question side of the journal RAG: question in, cited answer out.

    ask()
      store.index_missing()     embed entries saved while Ollama was down
      retrieve()
        store.*_search()        sqlite-vec (and FTS5 in hybrid mode)
        store.fuse()            merge the rankings into one list
      answer()
        build_prompt()          numbered <excerpt>s in date order
        llm.chat()
        make_sources()          [n] citations -> entries
"""

from datetime import date
from typing import NamedTuple

import numpy as np
from sqlmodel import Session

import config
from models.chunk import Chunk
from models.entry import Entry
from models.question_answer.ask_v1 import AskResponse, AskSource
from models.rag.journal_qa import citations, llm, prompt, store

MODES = ("vector", "hybrid", "keyword")


class Hit(NamedTuple):
    chunk: Chunk
    entry: Entry
    score: float  # cosine similarity to the question (0 in keyword mode)


def today() -> str:
    return date.today().isoformat()


def similarity(stored: bytes, query: np.ndarray | None) -> float:
    return float(np.frombuffer(stored, dtype=np.float32) @ query) if query is not None else 0.0


# ---------- retrieval ----------

def retrieve(
    session: Session,
    question: str,
    top_k: int = 8,
    from_date: date | None = None,
    to_date: date | None = None,
    *,
    mode: str | None = None,
) -> list[Hit]:
    """The top_k chunks for the question, best first. mode defaults to config.SEARCH_MODE."""
    mode = mode or config.SEARCH_MODE
    if mode not in MODES:
        raise ValueError(f"unknown search mode {mode!r}")
    n = max(top_k, config.CANDIDATES) if mode == "hybrid" else top_k  # deeper lists when merging two

    question_vector = None
    rankings = []
    if mode != "keyword":
        question_vector = store.unit(llm.embed(question, "search_query"))
        rankings.append(store.vector_search(session, question_vector, n, from_date, to_date))
    if mode != "vector":
        rankings.append(store.keyword_search(session, question, n, from_date, to_date))

    candidates = store.fuse(*rankings)[:top_k]
    rows = store.load(session, candidates)  # only now touch the chunk table, only for these
    return [Hit(*rows[i], similarity(rows[i][0].embedding, question_vector)) for i in candidates]


# ---------- answering ----------

def in_prompt_order(hits: list[Hit]) -> list[Hit]:
    """Date order: much easier for the model to reason about time. Excerpt [n] is hits[n-1]."""
    return sorted(hits, key=lambda h: (h.entry.entry_date, h.chunk.position))


def build_prompt(question: str, hits: list[Hit]) -> tuple[str, str, list[Hit]]:
    """(system prompt, user message, hits in excerpt order)."""
    hits = in_prompt_order(hits)
    excerpts = []
    for n, hit in enumerate(hits, start=1):
        title = f' title="{hit.entry.title}"' if hit.entry.title else ""
        excerpts.append(f'<excerpt n="{n}" date="{hit.entry.entry_date}"{title}>\n{hit.chunk.text}\n</excerpt>')
    user = "<journal>\n" + "\n\n".join(excerpts) + f"\n</journal>\n\nQuestion: {question}"
    return prompt.ANSWER_PROMPT.format(today=today()), user, hits


def make_sources(hits: list[Hit], cited: set[int]) -> list[AskSource]:
    return [
        AskSource(n=n, entry_uuid=h.entry.uuid, entry_date=h.entry.entry_date, title=h.entry.title,
                  excerpt=h.chunk.text[:300], score=round(h.score, 3), cited=n in cited)
        for n, h in enumerate(hits, start=1)
    ]


def answer(question: str, hits: list[Hit]) -> AskResponse:
    system, user, hits = build_prompt(question, hits)
    text = llm.chat(system, user)
    return AskResponse(answer=text, sources=make_sources(hits, citations.cited_numbers(text)))


def ask(session: Session, question: str, top_k: int = 8, from_date: date | None = None,
        to_date: date | None = None) -> AskResponse:
    store.index_missing(session)
    hits = retrieve(session, question, top_k, from_date, to_date)
    if not hits:
        return AskResponse(answer=prompt.NO_ENTRIES, sources=[])
    return answer(question, hits)
