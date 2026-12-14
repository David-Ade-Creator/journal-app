"""Talking to Ollama: plain HTTP + JSON. Every model call in the app goes through here."""

import json
from collections.abc import Iterator

import httpx
import numpy as np

import config


class AIUnavailable(Exception):
    """Ollama isn't running, or a model isn't pulled."""


def ollama(path: str, payload: dict) -> dict:
    try:
        r = httpx.post(config.OLLAMA_URL + path, json=payload, timeout=300)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError as e:
        raise AIUnavailable(f"Ollama {path} failed: {e}") from e


def embed(text: str, kind: str) -> np.ndarray:
    """Text -> vector. `kind` is "search_document" (an entry) or "search_query"
    (a question): nomic-embed-text was trained with these prefixes."""
    data = ollama("/api/embed", {"model": config.EMBED_MODEL, "input": f"{kind}: {text}"})
    return np.asarray(data["embeddings"][0], dtype=np.float32)


def messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# Low temperature = stick to the facts. num_ctx: Ollama's default context window is
# small and silently cuts off long prompts.
ANSWER_OPTIONS = {"temperature": 0.2, "num_ctx": 16384}


def chat(system: str, user: str) -> str:
    data = ollama("/api/chat", {
        "model": config.CHAT_MODEL, "stream": False, "options": ANSWER_OPTIONS,
        "messages": messages(system, user),
    })
    return data["message"]["content"].strip()


def chat_stream(system: str, user: str) -> Iterator[str]:
    """Like chat(), but yields the answer piece by piece as the model writes it.
    Ollama streams one JSON object per line."""
    payload = {"model": config.CHAT_MODEL, "stream": True, "options": ANSWER_OPTIONS,
               "messages": messages(system, user)}
    try:
        with httpx.stream("POST", config.OLLAMA_URL + "/api/chat", json=payload, timeout=300) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                msg = json.loads(line)
                if piece := msg.get("message", {}).get("content"):
                    yield piece
                if msg.get("done"):
                    return
    except httpx.HTTPError as e:
        raise AIUnavailable(f"Ollama /api/chat stream failed: {e}") from e


def chat_json(system: str, user: str, schema: dict, max_tokens: int = 1024, model: str | None = None) -> dict | None:
    """A reply forced into `schema` (Ollama's structured outputs), for the helper
    steps: query rewriting, reranking, citation checking. Returns None if the reply
    still isn't usable JSON, so callers can fall back instead of failing the question.
    max_tokens stops a small model repeating itself forever under constrained decoding.
    model defaults to config.CHAT_MODEL."""
    data = ollama("/api/chat", {
        "model": model or config.CHAT_MODEL, "stream": False, "format": schema,
        "options": {"temperature": 0, "num_ctx": 16384, "num_predict": max_tokens},
        "messages": messages(system, user),
    })
    try:
        return json.loads(data["message"]["content"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
