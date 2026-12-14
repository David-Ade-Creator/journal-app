import hashlib
import re

import numpy as np

from models.rag.journal_qa import llm


class FakeOllama:
    """Stands in for llm.embed / chat.

    embed: word-count vectors, so texts sharing words come out similar.
    chat: always `self.reply` (default cites excerpt 1).
    """

    def __init__(self):
        self.down = False
        self.last_user_prompt = None
        self.reply = "You wrote about this [1]."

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

