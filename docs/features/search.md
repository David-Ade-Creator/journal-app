# Search: sqlite-vec (+ optional hybrid)

> Finds the chunks of your journal closest in meaning to your question, inside SQLite.

## Why
Before, every chunk was loaded into Python and compared one by one. That gets slow as
the journal grows. sqlite-vec does the nearest-neighbour search inside the database.

## How it works
1. Your question becomes a vector (`llm.embed`, `search_query:` prefix).
2. sqlite-vec returns the closest chunk ids (`chunk_vec` table, cosine distance).
   The date filter runs *inside* the search, so a narrow date range still returns results.
3. Only those chunks are read from the `chunk` table (`store.load`).

**Hybrid mode** also runs a keyword search (FTS5, BM25, "run" matches "running") and
merges both rankings with reciprocal rank fusion (`store.fuse`).

## Where in the code
| File | What |
|---|---|
| `service/app/models/rag/journal_qa/store.py` | `vector_search`, `keyword_search`, `fuse`, `load`, index tables |
| `service/app/config/__init__.py` | `make_engine` loads sqlite-vec on every connection |
| `service/app/models/rag/journal_qa/engine.py` | `retrieve_with_queries` calls the searches |

## Switch it on / off
`JOURNAL_SEARCH=vector` (default) · `hybrid` · `keyword`

## Did it help? (eval)
| Mode | recall@8 | MRR |
|---|---|---|
| **vector (default)** | **0.949** | **0.978** |
| hybrid | 0.944 | 0.891 |

Hybrid scored lower: keyword matches added noise. So vector stays the default.

## Tests
`service/tests/app/service/test_journal_qa_store.py`

## Gotchas
- The index (`chunk_vec`, `chunk_fts`) can always be rebuilt from the `chunk` table without
  re-embedding. That happens on startup if it's out of step.
- Only delete chunks through `store.delete_chunks()`, or the index points at nothing.
