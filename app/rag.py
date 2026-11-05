"""RAG over your journal, fully local via Ollama.

Save:  entry text  -> embed() -> vector stored on the entry
Ask:   question    -> embed() -> most similar entries -> prompt -> chat() -> answer + [n] citations
"""

import os
import re
from datetime import date, datetime

import httpx
import numpy as np
from sqlmodel import Session, select

from app.models import AskResponse, AskSource, Entry, utc_now

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("JOURNAL_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("JOURNAL_CHAT_MODEL", "llama3.1:8b")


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


# ---------- phase 1: indexing ----------

def index(session: Session, entry: Entry) -> None:
    """Embed one entry. Date + title are included so they're searchable too."""
    header = entry.entry_date.isoformat() + (f" — {entry.title}" if entry.title else "")
    entry.embedding = embed(f"{header}\n{entry.body}", "search_document").tobytes()
    entry.indexed_at = utc_now()
    session.add(entry)
    session.commit()


def index_missing(session: Session) -> int:
    """Embed every entry that doesn't have an embedding yet."""
    missing = session.exec(select(Entry).where(Entry.embedding == None)).all()  # noqa: E711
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
- If the excerpts don't answer the question, say you couldn't find anything about it
  in the journal. Don't guess.
- Be concise: a short paragraph, or a few bullets for lists.
"""


def ask(
    session: Session,
    question: str,
    top_k: int = 8,
    from_date: date | None = None,
    to_date: date | None = None,
) -> AskResponse:
    index_missing(session)

    # 1. Retrieve: score every entry against the question, keep the best top_k.
    stmt = select(Entry).where(Entry.embedding != None)  # noqa: E711
    if from_date:
        stmt = stmt.where(Entry.entry_date >= from_date)
    if to_date:
        stmt = stmt.where(Entry.entry_date <= to_date)
    entries = session.exec(stmt).all()
    if not entries:
        return AskResponse(answer="There are no journal entries to search yet.", sources=[])

    vectors = np.stack([np.frombuffer(e.embedding, dtype=np.float32) for e in entries])
    query = embed(question, "search_query")
    scores = vectors @ query / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query) + 1e-9)
    best = np.argsort(scores)[::-1][:top_k]
    # Hand them to the model in date order: much easier to reason about time.
    best = sorted(best, key=lambda i: entries[i].entry_date)

    # 2. Augment: number the entries so the model can cite them.
    excerpts = "\n\n".join(
        f'<excerpt n="{n}" date="{entries[i].entry_date}"'
        + (f' title="{entries[i].title}"' if entries[i].title else "")
        + f">\n{entries[i].body}\n</excerpt>"
        for n, i in enumerate(best, start=1)
    )

    # 3. Generate.
    answer = chat(
        SYSTEM_PROMPT.format(today=date.today().isoformat()),
        f"<journal>\n{excerpts}\n</journal>\n\nQuestion: {question}",
    )

    # 4. Map the citations back to entries. Models write [1], [1][5] or [1, 5].
    cited = {int(n) for group in re.findall(r"\[([\d,\s]+)\]", answer) for n in re.findall(r"\d+", group)}
    sources = [
        AskSource(
            n=n,
            entry_uuid=entries[i].uuid,
            entry_date=entries[i].entry_date,
            title=entries[i].title,
            excerpt=entries[i].body[:300],
            score=round(float(scores[i]), 3),
            cited=n in cited,
        )
        for n, i in enumerate(best, start=1)
    ]
    return AskResponse(answer=answer, sources=sources)
