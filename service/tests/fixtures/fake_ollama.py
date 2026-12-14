import hashlib
import re

import numpy as np

from models.rag.journal_qa import llm


class FakeOllama:
    """Stands in for llm.embed / chat / chat_stream / chat_json.

    embed: word-count vectors, so texts sharing words come out similar.
    chat / chat_stream: always `self.reply` (default cites excerpt 1).
    chat_json: `self.json_replies[schema title]`, e.g. json_replies["rerank"] = {...}.
      Missing = None = "the model returned junk", so every helper step falls back.
    """

    def __init__(self):
        self.down = False
        self.last_user_prompt = None
        self.reply = "You wrote about this [1]."
        self.json_replies: dict[str, dict] = {}
        self.json_calls: list[tuple[str, str]] = []  # (schema title, user message)
        self.json_models: list[str | None] = []      # model asked for, per chat_json call

    def check_up(self):
        if self.down:
            raise llm.AIUnavailable("fake outage")

    def embed(self, text, kind):
        self.check_up()
        v = np.zeros(256, dtype=np.float32)
        for word in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1
        return v

    def chat(self, system, user):
        self.check_up()
        self.last_user_prompt = user
        return self.reply

    def chat_stream(self, system, user):
        self.check_up()
        self.last_user_prompt = user
        words = self.reply.split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")

    def chat_json(self, system, user, schema, max_tokens=1024, model=None):
        self.check_up()
        self.json_calls.append((schema["title"], user))
        self.json_models.append(model)
        return self.json_replies.get(schema["title"])
