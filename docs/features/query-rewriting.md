# Query rewriting

> The model turns a broad question into extra, more specific search queries.

## Why
"How has work gone?" misses entries that never say "work", like "Atlas finally launched".

## How it works
1. The model gets the question and writes up to 3 short search queries
   (`"Atlas launch"`, `"manager feedback"`).
2. The question plus each query is searched.
3. The rankings are merged (`store.fuse`).
4. If the model's reply is unusable, only the question is searched.

## Where in the code
| File | What |
|---|---|
| `service/app/models/rag/journal_qa/engine.py` | `search_queries()` |
| `service/app/models/rag/journal_qa/prompt.py` | `REWRITE_PROMPT`, `REWRITE_SCHEMA` |

## Switch it on / off
`JOURNAL_QUERY_REWRITE=1` to turn on. **Off by default.**

## Did it help? (eval)
| | recall@3 | recall@8 | MRR |
|---|---|---|---|
| vector only | 0.921 | 0.949 | 0.978 |
| + rewrite | 0.932 | 0.949 | 1.0 |
| rerank + rewrite | 0.957 | 0.986 | 1.0 (same as rerank alone) |

Cost: one model call per question. With the reranker on, it added nothing and made
retrieval about 4x slower, so it's off.

## Tests
`service/tests/app/service/test_journal_qa_engine.py` (query rewriting section)

## Gotchas
The page shows "Searched for: …" when rewriting is on, so you can see what it tried.
