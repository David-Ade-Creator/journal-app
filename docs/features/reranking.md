# Reranking

> The model re-orders the search results by how useful they are for *this* question.

## Why
Vector search finds chunks that *sound* similar, not always the ones that answer the question.

## How it works
1. Search returns a shortlist of 20 chunks.
2. The model scores each one 0–10 for the question.
3. The best 8 go into the prompt.
4. Ties and unscored chunks keep their search order. An unusable reply keeps the search order.

## Where in the code
| File | What |
|---|---|
| `service/app/models/rag/journal_qa/engine.py` | `rerank()`, shortlist size in `retrieve_with_queries()` |
| `service/app/models/rag/journal_qa/prompt.py` | `RERANK_PROMPT`, `rerank_schema()` |
| `service/app/config/__init__.py` | `RERANK_CANDIDATES = 20` |

## Switch it on / off
`JOURNAL_RERANK=0` to turn off. **On by default.**

## Did it help? (eval)
| | recall@3 | recall@8 | MRR |
|---|---|---|---|
| vector only | 0.921 | 0.949 | 0.978 |
| **+ rerank** | **0.957** | **0.986** | **1.0** |

Fixed "How has work gone?". Cost: about 10 s per question, before the answer starts streaming.

## Tests
`service/tests/app/service/test_journal_qa_engine.py` (reranking section)

## Gotchas
**The first version silently did nothing.** Asked for an array of scores, the model
returned an empty list every time, so the code fell back to the search order. Fixed by
asking for one required key per excerpt: `{"1": 7, "2": 0, …}`. The eval caught it:
the scores were identical with and without reranking.
