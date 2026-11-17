"""RAG over your journal, fully local via Ollama.

Save:  entry -> chunk_text() -> embed() each chunk -> Chunk rows
Ask:   question -> retrieve() most similar chunks -> answer(): prompt -> chat() -> [n] citations
"""

import os
import re
from datetime import date
from typing import NamedTuple

import httpx
import numpy as np
from sqlmodel import Session, delete, select

from app.models import AskResponse, AskSource, Chunk, Entry, utc_now

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("JOURNAL_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("JOURNAL_CHAT_MODEL", "qwen2.5:14b")
MAX_CHUNK_CHARS = 1200


class AIUnavailable(Exception):
    """Ollama isn't running, or a model isn't pulled."""


# ---------- talking to Ollama (plain HTTP + JSON) ----------

def ollama(path: str, payload: dict) -> dict:
    try:
        r = httpx.post(OLLAMA_URL + path, json=payload, timeout=300)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError as e:
        raise AIUnavailable(f"Ollama {path} failed: {e}") from e


def embed(text: str, kind: str) -> np.ndarray:
    """Text -> vector. `kind` is "search_document" (an entry) or "search_query"
    (a question): nomic-embed-text was trained with these prefixes."""
    data = ollama("/api/embed", {"model": EMBED_MODEL, "input": f"{kind}: {text}"})
    return np.asarray(data["embeddings"][0], dtype=np.float32)


def chat(system: str, user: str) -> str:
    data = ollama("/api/chat", {
        "model": CHAT_MODEL,
        "stream": False,
        # Low temperature = stick to the facts. num_ctx: Ollama's default context
        # window is small and silently cuts off long prompts.
        "options": {"temperature": 0.2, "num_ctx": 16384},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    })
    return data["message"]["content"].strip()


# ---------- vector maths ----------

def unit(v: np.ndarray) -> np.ndarray:
    """Scale a vector to length 1. For length-1 vectors, cosine similarity is
    just the dot product, so every stored vector and every question goes
    through this."""
    norm = np.linalg.norm(v)
    return v / norm if norm else v


def top_k_similar(query: np.ndarray, vectors: list[bytes], k: int) -> list[tuple[int, float]]:
    """(index, score) of the k stored vectors most similar to `query`, best first."""
    matrix = np.array([np.frombuffer(v, dtype=np.float32) for v in vectors])
    scores = matrix @ query               # cosine similarity: everything is unit length
    best = np.argsort(-scores)[:k]        # highest score first, keep k
    return [(int(i), float(scores[i])) for i in best]


# ---------- phase 1: indexing ----------

def chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split into paragraphs (blank lines), then pack neighbouring paragraphs
    together up to max_chars. A paragraph that's too long on its own is split
    at sentence ends. Most journal entries come out as a single chunk."""
    pieces = []
    for para in re.split(r"\n\s*\n", text.strip()):
        if len(para) <= max_chars:
            pieces.append(para)
        else:
            pieces += re.split(r"(?<=[.!?])\s+", para)

    chunks: list[str] = []
    for piece in pieces:
        if chunks and len(chunks[-1]) + len(piece) + 2 <= max_chars:
            chunks[-1] += "\n\n" + piece
        else:
            chunks.append(piece)
    return chunks


def index(session: Session, entry: Entry) -> None:
    """Embed an entry's chunks. Date + title go in front of every chunk so a
    chunk from the middle of an entry still knows which day it's from."""
    header = entry.entry_date.isoformat() + (f" — {entry.title}" if entry.title else "")
    chunks = chunk_text(entry.body)
    vectors = [unit(embed(f"{header}\n{c}", "search_document")) for c in chunks]  # before touching the DB

    session.exec(delete(Chunk).where(Chunk.entry_uuid == entry.uuid))
    for position, (text, vector) in enumerate(zip(chunks, vectors)):
        session.add(Chunk(entry_uuid=entry.uuid, position=position, text=text, embedding=vector.tobytes()))
    entry.indexed_at = utc_now()
    session.add(entry)
    session.commit()


def index_missing(session: Session) -> int:
    """Embed every entry that isn't indexed yet."""
    missing = session.exec(select(Entry).where(Entry.indexed_at == None)).all()  # noqa: E711
    for entry in missing:
        index(session, entry)
    return len(missing)


# ---------- phase 2: answering ----------

SYSTEM_PROMPT = """\
You answer questions about the user's personal journal. Today is {today}.
You are given numbered excerpts from their journal entries, each with its date.

Rules:
- Use ONLY the excerpts. Do not invent events, feelings, people or dates.
- Speak to the user as "you" ("you wrote that...").
- Cite the excerpts you rely on with their numbers in square brackets at the end of the
  sentence, e.g. "...you ran 10k [5]." Never use a citation in place of a date or as part
  of the sentence ("by [5]" is wrong; "by June 2026 [5]" is right).
- Mention dates when they matter, especially for "when" or "how has X changed" questions.
- Excerpts are ranked by similarity, not relevance; ignore ones that don't help.
- If the excerpts don't answer the question, reply with exactly this sentence and nothing
  else (no citations, no guessing): I couldn't find anything about that in your journal.
- Be concise: a short paragraph, or a few bullets for lists.
"""


# Fixed wording, so code (and the eval) can tell a refusal apart without asking a model.
NOT_FOUND = "I couldn't find anything about that in your journal."
assert NOT_FOUND in SYSTEM_PROMPT


class Hit(NamedTuple):
    chunk: Chunk
    entry: Entry
    score: float  # cosine similarity to the question


def retrieve(
    session: Session,
    question: str,
    top_k: int = 8,
    from_date: date | None = None,
    to_date: date | None = None,
) -> list[Hit]:
    """The top_k chunks most similar to the question, best first."""
    stmt = select(Chunk, Entry).join(Entry)
    if from_date:
        stmt = stmt.where(Entry.entry_date >= from_date)
    if to_date:
        stmt = stmt.where(Entry.entry_date <= to_date)
    rows = session.exec(stmt).all()  # [(chunk, entry), ...]
    if not rows:
        return []
    query = unit(embed(question, "search_query"))
    return [Hit(*rows[i], score) for i, score in top_k_similar(query, [c.embedding for c, _ in rows], top_k)]


def in_prompt_order(hits: list[Hit]) -> list[Hit]:
    """Date order: much easier for the model to reason about time. Excerpt [n] is hits[n-1]."""
    return sorted(hits, key=lambda h: (h.entry.entry_date, h.chunk.position))


def answer(question: str, hits: list[Hit]) -> AskResponse:
    """Number the hits as excerpts, ask the model, map its [n] citations back to entries."""
    hits = in_prompt_order(hits)
    excerpts = []
    for n, hit in enumerate(hits, start=1):
        title = f' title="{hit.entry.title}"' if hit.entry.title else ""
        excerpts.append(f'<excerpt n="{n}" date="{hit.entry.entry_date}"{title}>\n{hit.chunk.text}\n</excerpt>')

    text = chat(
        SYSTEM_PROMPT.format(today=date.today().isoformat()),
        "<journal>\n" + "\n\n".join(excerpts) + f"\n</journal>\n\nQuestion: {question}",
    )

    # Models write [1], [1][5] or [1, 5].
    cited = {int(n) for group in re.findall(r"\[([\d,\s]+)\]", text) for n in re.findall(r"\d+", group)}
    sources = [
        AskSource(
            n=n,
            entry_uuid=hit.entry.uuid,
            entry_date=hit.entry.entry_date,
            title=hit.entry.title,
            excerpt=hit.chunk.text[:300],
            score=round(hit.score, 3),
            cited=n in cited,
        )
        for n, hit in enumerate(hits, start=1)
    ]
    return AskResponse(answer=text, sources=sources)


def ask(
    session: Session,
    question: str,
    top_k: int = 8,
    from_date: date | None = None,
    to_date: date | None = None,
) -> AskResponse:
    index_missing(session)
    hits = retrieve(session, question, top_k, from_date, to_date)
    if not hits:
        return AskResponse(answer="There are no journal entries to search yet.", sources=[])
    return answer(question, hits)
