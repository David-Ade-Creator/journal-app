"""Every prompt and output schema the engine uses, in one place.

Schemas have a "title" so tests (and logs) can tell the helper calls apart.

Lists of results use one required key per item ({"1": ..., "2": ...}), built per call,
not an array: under constrained decoding a model may close an array straight away
and return nothing, but it can't skip a required key.
"""


def numbered_schema(title: str, n: int, value_type: str) -> dict:
    keys = [str(i) for i in range(1, n + 1)]
    return {"title": title, "type": "object",
            "properties": {k: {"type": value_type} for k in keys}, "required": keys}

# ---------- answering ----------

ANSWER_PROMPT = """\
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
assert NOT_FOUND in ANSWER_PROMPT

NO_ENTRIES = "There are no journal entries to search yet."


# ---------- query rewriting ----------

REWRITE_PROMPT = """\
You turn a question about someone's personal journal into search queries. Today is {today}.

The journal is searched by meaning, one query at a time, so a broad question like
"how has work gone?" misses entries that never use the word "work". Write up to 3 short
queries that would find the entries needed to answer it: name the concrete events,
people, places, activities or feelings the question is really about. Give different
angles, not rephrasings of the question. Do not answer the question.
"""

REWRITE_SCHEMA = {
    "title": "rewrite",
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
}


# ---------- reranking ----------

RERANK_PROMPT = """\
You rank journal excerpts by how useful they are for answering a question.

Score every excerpt from 0 (irrelevant) to 10 (directly answers it). An excerpt that
answers part of the question counts as useful: for "how has X changed?" or "what did I
do about Y?", each step or event along the way matters. Return a JSON object mapping
each excerpt's number to its score, e.g. {"1": 7, "2": 0, ...}.
"""


def rerank_schema(n: int) -> dict:
    return numbered_schema("rerank", n, "integer")


# ---------- citation checking ----------

CHECK_PROMPT = """\
You check sentences from an answer about someone's journal against the excerpts they cite.

Return a JSON object mapping each sentence's number to a quote: the exact words from
the cited excerpt(s) that state what the sentence says, copied word for word. Use ""
if the cited excerpts don't say it (the sentence adds something, gets a detail wrong,
or cites the wrong excerpt).
"""


def check_schema(n: int) -> dict:
    return numbered_schema("citation_check", n, "string")
