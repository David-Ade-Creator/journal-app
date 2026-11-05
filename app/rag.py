"""RAG over journal entries, fully local via Ollama.

Indexing:   entry body -> chunks -> embeddings (nomic-embed-text) -> EntryChunk rows
Answering:  question -> embedding -> cosine top-k chunks -> numbered prompt
            -> chat model (llama3.1:8b) -> answer with [n] citations -> sources
"""

import os
import re
from datetime import date
from typing import Optional, Protocol

import httpx
import numpy as np
from sqlmodel import Session, delete, select

from app.models import AskResponse, AskSource, Entry, EntryChunk, utc_now

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("JOURNAL_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("JOURNAL_CHAT_MODEL", "llama3.1:8b")
MAX_CHUNK_CHARS = 1200


class AIUnavailable(Exception):
    pass


class AI(Protocol):
    embed_model: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
    def chat(self, system: str, user: str) -> str: ...


class OllamaAI:
    def __init__(self, base_url: str = OLLAMA_URL, embed_model: str = EMBED_MODEL,
                 chat_model: str = CHAT_MODEL):
        self.base_url = base_url
        self.embed_model = embed_model
        self.chat_model = chat_model

    def _post(self, path: str, payload: dict, timeout: float) -> dict:
        try:
            r = httpx.post(f"{self.base_url}{path}", json=payload, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError as e:
            raise AIUnavailable(f"Ollama request to {path} failed: {e}") from e

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return self._post("/api/embed", {"model": self.embed_model, "input": texts}, 120)[
            "embeddings"
        ]

    # nomic-embed-text is trained with these task prefixes; they noticeably
    # improve question->passage matching.
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([f"search_query: {text}"])[0]

    def chat(self, system: str, user: str) -> str:
        data = self._post(
            "/api/chat",
            {
                "model": self.chat_model,
                "stream": False,
                "options": {"temperature": 0.2},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            300,
        )
        return data["message"]["content"].strip()


def get_ai() -> AI:
    return OllamaAI()


# ---------- indexing ----------

def chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Group paragraphs into chunks of at most ~max_chars (a single huge
    paragraph is split on sentence boundaries)."""
    pieces: list[str] = []
    for para in (p.strip() for p in re.split(r"\n\s*\n", text)):
        if not para:
            continue
        if len(para) <= max_chars:
            pieces.append(para)
            continue
        current = ""
        for sentence in re.split(r"(?<=[.!?])\s+", para):
            if current and len(current) + len(sentence) + 1 > max_chars:
                pieces.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            pieces.append(current)

    chunks: list[str] = []
    for piece in pieces:
        if chunks and len(chunks[-1]) + len(piece) + 2 <= max_chars:
            chunks[-1] = f"{chunks[-1]}\n\n{piece}"
        else:
            chunks.append(piece)
    return chunks or [text.strip()]


def _doc_text(entry: Entry, chunk: str) -> str:
    # Date + title go into the embedded text so "my birthday" / "in March"
    # style questions can match on them too.
    header = entry.entry_date.isoformat() + (f" — {entry.title}" if entry.title else "")
    return f"{header}\n{chunk}"


def index_entry(session: Session, ai: AI, entry: Entry) -> None:
    chunks = chunk_text(entry.body)
    vectors = ai.embed_documents([_doc_text(entry, c) for c in chunks])
    session.exec(delete(EntryChunk).where(EntryChunk.entry_uuid == entry.uuid))
    for i, (text, vec) in enumerate(zip(chunks, vectors)):
        session.add(
            EntryChunk(
                entry_uuid=entry.uuid,
                chunk_index=i,
                text=text,
                embedding=np.asarray(vec, dtype=np.float32).tobytes(),
                embed_model=ai.embed_model,
            )
        )
    entry.indexed_at = utc_now()
    session.add(entry)
    session.commit()


def index_pending(session: Session, ai: AI) -> int:
    """Embed entries that were never indexed, were edited since, or were
    indexed with a different embedding model."""
    stale_model = select(EntryChunk.entry_uuid).where(EntryChunk.embed_model != ai.embed_model)
    pending = session.exec(
        select(Entry).where(
            (Entry.indexed_at == None) | Entry.uuid.in_(stale_model)  # noqa: E711
        )
    ).all()
    for entry in pending:
        index_entry(session, ai, entry)
    return len(pending)


# ---------- answering ----------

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


def search(
    session: Session,
    ai: AI,
    question: str,
    top_k: int,
    from_date: Optional[date] = None,
    to_date: Optional[date] = None,
) -> list[tuple[float, EntryChunk, Entry]]:
    stmt = select(EntryChunk, Entry).join(Entry).where(EntryChunk.embed_model == ai.embed_model)
    if from_date:
        stmt = stmt.where(Entry.entry_date >= from_date)
    if to_date:
        stmt = stmt.where(Entry.entry_date <= to_date)
    rows = session.exec(stmt).all()
    if not rows:
        return []

    matrix = np.stack([np.frombuffer(c.embedding, dtype=np.float32) for c, _ in rows])
    query = np.asarray(ai.embed_query(question), dtype=np.float32)
    scores = (matrix @ query) / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query) + 1e-9)
    order = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), rows[i][0], rows[i][1]) for i in order]


def answer_question(
    session: Session,
    ai: AI,
    question: str,
    top_k: int = 8,
    from_date: Optional[date] = None,
    to_date: Optional[date] = None,
) -> AskResponse:
    index_pending(session, ai)
    hits = search(session, ai, question, top_k, from_date, to_date)
    if not hits:
        return AskResponse(answer="There are no journal entries to search yet.", sources=[])

    # Present excerpts in date order: easier for the model to reason about time.
    hits.sort(key=lambda h: (h[2].entry_date, h[1].chunk_index))
    excerpts = "\n\n".join(
        f'<excerpt n="{n}" date="{entry.entry_date.isoformat()}"'
        + (f' title="{entry.title}"' if entry.title else "")
        + f">\n{chunk.text}\n</excerpt>"
        for n, (_, chunk, entry) in enumerate(hits, start=1)
    )
    user_msg = f"<journal>\n{excerpts}\n</journal>\n\nQuestion: {question}"
    answer = ai.chat(SYSTEM_PROMPT.format(today=date.today().isoformat()), user_msg)

    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    sources = [
        AskSource(
            n=n,
            entry_uuid=entry.uuid,
            entry_date=entry.entry_date,
            title=entry.title,
            excerpt=chunk.text[:300],
            score=round(score, 3),
            cited=n in cited,
        )
        for n, (score, chunk, entry) in enumerate(hits, start=1)
    ]
    return AskResponse(answer=answer, sources=sources)
