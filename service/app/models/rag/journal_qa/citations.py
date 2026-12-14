"""Finding citations in an answer and checking claims are backed up.

The eval's judge quotes the words that support each claim; quote_in() / supported()
check that quote really is in the excerpts and that every number in the claim appears
there, rather than trusting the judge.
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

