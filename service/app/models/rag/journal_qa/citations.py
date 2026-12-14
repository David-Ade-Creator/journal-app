"""Finding citations in an answer and checking they're backed up.

The model is asked to quote the words that support each cited sentence; the code
then checks that quote really is in the cited excerpt and that every number in the
sentence appears there. The model finds, the code verifies: a made-up quote or a
wrong number fails without having to trust the model's judgement.

The eval's judge uses the same quote_in() / supported() checks.
"""

import re

CITATION = re.compile(r"\[([\d,\s]+)\]")  # [1], [1, 5]; [1][5] is two matches
NUMBER = re.compile(r"\d+(?:[,.]\d+)*")    # 41,000  8.5  2026  (no trailing full stop)


def cited_numbers(text: str) -> set[int]:
    return {int(n) for group in CITATION.findall(text) for n in re.findall(r"\d+", group)}


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9£']+", text.lower().replace("’", "'"))


def quote_in(quote: str, source: str) -> bool:
    """Is the quote really in the source? Lenient: 80% of its words must appear,
    so small copying slips pass but an empty or invented quote doesn't."""
    q = words(quote)
    if len(q) < 2:
        return False
    have = set(words(source))
    return sum(w in have for w in q) / len(q) >= 0.8


def supported(claim: str, quote: str, source: str) -> bool:
    """The quote is real AND every number in the claim appears in the source, so a
    real quote of "£8,200" can't vouch for a claim of "£9,500". Citation markers are
    removed first: the 2 in "[2]" isn't a fact."""
    numbers = set(NUMBER.findall(CITATION.sub("", claim)))
    return quote_in(quote, source) and numbers <= set(NUMBER.findall(source))


def cited_sentences(answer: str) -> list[str]:
    """The sentences (or bullet lines) of an answer that carry a citation, exactly as
    they appear in it, so the UI can find and mark them. A citation the model put after
    the full stop ("...10k. [5]") is joined back onto its sentence."""
    pieces: list[str] = []
    for piece in re.split(r"(?<=[.!?])\s+|\n+", answer):
        piece = piece.strip()
        if not piece:
            continue
        if pieces and not CITATION.sub("", piece).strip(" .,;"):
            pieces[-1] += " " + piece  # just "[5]." on its own: belongs to the sentence before
        else:
            pieces.append(piece)
    return [p for p in pieces if cited_numbers(p)]
