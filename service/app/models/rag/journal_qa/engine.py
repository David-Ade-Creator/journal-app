"""The question side of the journal RAG: question in, cited answer out.

    ask() / prepare()
      store.index_missing()            embed entries saved while Ollama was down
      retrieve()
        search_queries()   [rewrite]   question -> question + up to 3 LLM search queries
        store.*_search()               each query: sqlite-vec (and FTS5 in hybrid mode)
        store.fuse()                   merge the rankings into one shortlist
        rerank()           [rerank]    LLM scores the shortlist, best first
    answer() / stream_answer()
      build_prompt()                   numbered <excerpt>s in date order
      llm.chat() / llm.chat_stream()
      finish()                         [n] -> sources, check_citations()  [citation check]

[rewrite], [rerank] and [citation check] are switched by config flags. Each helper
step falls back to "as if it were off" when the model's reply is unusable, so a bad
helper reply never fails a question.
"""

import logging
from collections.abc import Iterator
from datetime import date
from typing import NamedTuple

import numpy as np
from sqlmodel import Session

import config
from models.chunk import Chunk
from models.entry import Entry
from models.question_answer.ask_v1 import AskResponse, AskSource, CitationCheck
from models.rag.journal_qa import citations, llm, prompt, store

logger = logging.getLogger("journal")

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

def search_queries(question: str, rewrite: bool | None = None) -> list[str]:
    """The question itself, plus (with rewriting on) up to 3 search queries from the
    model that name what the question is really about:
    "how has work gone?" -> "Atlas launch", "manager feedback", "promotion"."""
    queries = [question]
    if not (config.QUERY_REWRITE if rewrite is None else rewrite):
        return queries
    reply = llm.chat_json(prompt.REWRITE_PROMPT.format(today=today()), question, prompt.REWRITE_SCHEMA, max_tokens=200)
    extra = reply.get("queries") if isinstance(reply, dict) else None
    for q in extra if isinstance(extra, list) else []:
        if isinstance(q, str) and q.strip() and q.strip().lower() not in {x.lower() for x in queries}:
            queries.append(q.strip())
    return queries[:4]


def rerank(question: str, hits: list[Hit]) -> list[Hit]:
    """The model scores every shortlisted chunk 0-10 for this question; best first.
    Ties, and chunks it didn't score, keep their search order. If the reply is
    unusable the search order stands."""
    passages = "\n\n".join(f"[{n}] {h.entry.entry_date}: {h.chunk.text[:600]}" for n, h in enumerate(hits, start=1))
    reply = llm.chat_json(prompt.RERANK_PROMPT, f"Question: {question}\n\n<excerpts>\n{passages}\n</excerpts>",
                          prompt.rerank_schema(len(hits)), max_tokens=32 + 12 * len(hits),
                          model=config.RERANK_MODEL)
    reply = reply if isinstance(reply, dict) else {}
    scores = {n: reply[str(n)] for n in range(1, len(hits) + 1)
              if isinstance(reply.get(str(n)), (int, float)) and not isinstance(reply.get(str(n)), bool)}
    if not scores:
        return hits
    order = sorted(range(len(hits)), key=lambda i: (-scores.get(i + 1, -1), i))
    return [hits[i] for i in order]


def retrieve_with_queries(
    session: Session,
    question: str,
    top_k: int = 8,
    from_date: date | None = None,
    to_date: date | None = None,
    *,
    mode: str | None = None,
    rewrite: bool | None = None,
    rerank_hits: bool | None = None,
) -> tuple[list[Hit], list[str]]:
    """The top_k chunks for the question, best first, and the queries searched for.
    mode / rewrite / rerank_hits default to the config flags."""
    mode = mode or config.SEARCH_MODE
    if mode not in MODES:
        raise ValueError(f"unknown search mode {mode!r}")
    use_rerank = config.RERANK if rerank_hits is None else rerank_hits

    queries = search_queries(question, rewrite)
    logger.info("search queries: %s", queries)
    shortlist = max(top_k, config.RERANK_CANDIDATES) if use_rerank else top_k
    fusing = len(queries) > 1 or mode == "hybrid"
    n = max(shortlist, config.CANDIDATES) if fusing else shortlist  # deeper lists when merging several

    question_vector = None
    rankings = []
    for q in queries:
        if mode != "keyword":
            vector = store.unit(llm.embed(q, "search_query"))
            question_vector = vector if question_vector is None else question_vector  # queries[0] is the question
            rankings.append(store.vector_search(session, vector, n, from_date, to_date))
        if mode != "vector":
            rankings.append(store.keyword_search(session, q, n, from_date, to_date))

    candidates = store.fuse(*rankings)[:shortlist]
    rows = store.load(session, candidates)  # only now touch the chunk table, only for these
    hits = [Hit(*rows[i], similarity(rows[i][0].embedding, question_vector)) for i in candidates]
    if use_rerank and len(hits) > 1:
        hits = rerank(question, hits)
    return hits[:top_k], queries


def retrieve(session: Session, question: str, top_k: int = 8, from_date: date | None = None,
             to_date: date | None = None, **options) -> list[Hit]:
    return retrieve_with_queries(session, question, top_k, from_date, to_date, **options)[0]


def prepare(session: Session, question: str, top_k: int = 8, from_date: date | None = None,
            to_date: date | None = None) -> tuple[list[Hit], list[str]]:
    """Everything that needs the database, done before answering (or streaming) starts."""
    store.index_missing(session)
    return retrieve_with_queries(session, question, top_k, from_date, to_date)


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


def check_citations(answer_text: str, hits: list[Hit]) -> list[CitationCheck] | None:
    """For each cited sentence: the model quotes the cited excerpt's supporting words,
    the code verifies the quote and the numbers (citations.supported). A citation
    to an excerpt that doesn't exist fails on its own. None = the model's reply was unusable."""
    sentences = citations.cited_sentences(answer_text)
    if not sentences:
        return []
    excerpts = "\n\n".join(f"[{n}] {h.entry.entry_date}: {h.chunk.text}" for n, h in enumerate(hits, start=1))
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(sentences, start=1))
    reply = llm.chat_json(prompt.CHECK_PROMPT, f"<excerpts>\n{excerpts}\n</excerpts>\n\n<sentences>\n{numbered}\n</sentences>",
                          prompt.check_schema(len(sentences)), max_tokens=64 + 80 * len(sentences))
    if not isinstance(reply, dict):
        return None
    quotes = {int(k): v for k, v in reply.items() if k.isdigit() and isinstance(v, str)}

    checks = []
    for i, sentence in enumerate(sentences, start=1):
        cited = sorted(citations.cited_numbers(sentence))
        real = [n for n in cited if 1 <= n <= len(hits)]
        source = "\n".join(f"{hits[n - 1].entry.entry_date} {hits[n - 1].entry.title or ''}\n{hits[n - 1].chunk.text}"
                           for n in real)
        quote = quotes.get(i, "")
        ok = len(real) == len(cited) and citations.supported(sentence, quote, source)
        checks.append(CitationCheck(sentence=sentence, cited=cited, supported=ok, quote=quote))
    return checks


def finish(answer_text: str, hits: list[Hit], check: bool | None = None) -> AskResponse:
    """The model's text -> the full response: which excerpts it cited, and (with the
    citation check on) whether each cited sentence holds up. `hits` in excerpt order."""
    use_check = config.CITATION_CHECK if check is None else check
    checks = None
    if use_check:
        checks = [] if prompt.NOT_FOUND in answer_text else check_citations(answer_text, hits)
    return AskResponse(answer=answer_text, sources=make_sources(hits, citations.cited_numbers(answer_text)),
                       checks=checks)


def answer(question: str, hits: list[Hit], check: bool | None = None) -> AskResponse:
    system, user, hits = build_prompt(question, hits)
    return finish(llm.chat(system, user), hits, check)


def stream_answer(question: str, hits: list[Hit], queries: list[str]) -> Iterator[tuple[str, object]]:
    """Events for the streaming endpoint, in order:
    ("sources", [...]) the excerpts the model is reading, before it writes anything
    ("token", "...")   each piece of the answer as it's written
    ("done", AskResponse) the final answer with citations marked and checks run"""
    system, user, hits = build_prompt(question, hits)
    yield "sources", make_sources(hits, set())
    parts = []
    for piece in llm.chat_stream(system, user):
        parts.append(piece)
        yield "token", piece
    result = finish("".join(parts).strip(), hits)
    result.queries = queries
    yield "done", result


def ask(session: Session, question: str, top_k: int = 8, from_date: date | None = None,
        to_date: date | None = None) -> AskResponse:
    hits, queries = prepare(session, question, top_k, from_date, to_date)
    if not hits:
        return AskResponse(answer=prompt.NO_ENTRIES, sources=[], queries=queries)
    result = answer(question, hits)
    result.queries = queries
    return result
