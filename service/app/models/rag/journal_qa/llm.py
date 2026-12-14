"""Talking to Ollama: plain HTTP + JSON. Every model call in the app goes through here."""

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

