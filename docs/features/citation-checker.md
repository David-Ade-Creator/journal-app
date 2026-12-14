# Citation checker

> Checks each cited sentence really is backed by the excerpt it cites, and underlines the ones that aren't.

## Why
A model can cite `[2]` for something excerpt 2 never says, or get a number wrong.

## How it works
1. The code finds every sentence with a citation.
2. The model quotes the words in the cited excerpt that back each sentence up.
3. The code checks:
   - the quote really is in that excerpt (80% of its words)
   - every number in the sentence appears in the excerpt
   - the cited excerpt exists
4. Failed sentences are underlined on the page.

**The model finds, the code verifies**, so a made-up quote or a wrong number can't pass.

## Where in the code
| File | What |
|---|---|
| `service/app/models/rag/journal_qa/citations.py` | `cited_sentences()`, `quote_in()`, `supported()` |
| `service/app/models/rag/journal_qa/engine.py` | `check_citations()`, `finish()` |
| `service/app/models/rag/journal_qa/prompt.py` | `CHECK_PROMPT`, `check_schema()` |

## Switch it on / off
`JOURNAL_CITATION_CHECK=0` to turn off. **On by default.**

## Did it help? (eval)
| | Before | With rerank + check |
|---|---|---|
| correct | 0.891 | 1.0 |
| faithful | 0.923 | 0.962 |
| checker agrees with the judge | – | 0.923 |

Cost: one model call after each answer.

## Tests
`service/tests/app/service/test_journal_qa_engine.py` (citation checking section)

## Gotchas
- Refusals ("I couldn't find anything…") skip the check.
- An unusable reply gives `checks: null`; the answer is still shown.
- Same array bug as the reranker, same fix: one key per sentence.
