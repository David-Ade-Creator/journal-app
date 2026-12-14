# Journal Data Plane

> Overview and layout live in [DOMAIN.md](./DOMAIN.md). This is the deeper dive: APIs,
> storage, the RAG engine, the eval and settings.

## API Endpoints

All under `service/app/api/`, versioned per module. Interactive docs at `/docs`.

| Endpoint | Module | What it does |
|---|---|---|
| `POST/GET /v1/entries`, `GET/PATCH/DELETE /v1/entries/{uuid}` | `entry_api_v1` | Entry CRUD; saving re-indexes the entry |
| `POST /v1/ask` | `ask_api_v1` | Question → `AskResponse`: answer, sources, queries searched, citation checks |
| `POST /v1/ask/stream` | `ask_api_v1` | Same, as Server-Sent Events: `sources`, `token`…, then `done` (or `error`) |
| `POST /v1/reindex` | `ask_api_v1` | Re-embed everything (after changing `JOURNAL_EMBED_MODEL`) |
| `POST/GET /v1/feedback` | `feedback_api_v1` | Save 👍/👎 on an answer; list them (`?rating=-1`) |

If Ollama is unreachable, endpoints that need it return **503**. Saving an entry still works.

## Storage

One SQLite file, `journal.db` at the repo root, with the sqlite-vec extension loaded on
every connection (`config.make_engine`).

| Table | Holds |
|---|---|
| `entry` | Your writing: title, body, date, `indexed_at` (None = not searchable yet) |
| `chunk` | Pieces of entries + embedding bytes. **Source of truth** for the index |
| `chunk_vec` | sqlite-vec virtual table: vector search inside SQLite, date filter inside the search |
| `chunk_fts` | FTS5 virtual table: keyword search (BM25, stemmed), used in hybrid mode |
| `feedback` | 👍/👎 with the question, answer, comment and cited entries |

The index tables are rebuilt from `chunk` on startup if they're missing or out of step,
without re-embedding. Chunks are only deleted through `store.delete_chunks()`, which removes
their index rows too.

## RAG Engine (`service/app/models/rag/journal_qa/`)

| File | Job |
|---|---|
| `engine.py` | The pipeline: `retrieve()` (rewrite → search → fuse → rerank), `answer()`, `stream_answer()`, `check_citations()` |
| `store.py` | Chunking, indexing, the search index, `vector_search` / `keyword_search` / `fuse` |
| `llm.py` | Every Ollama call: `embed`, `chat`, `chat_stream`, `chat_json` (schema-constrained) |
| `prompt.py` | Every prompt and output schema |
| `citations.py` | Finding `[n]` citations, splitting cited sentences, verifying quotes and numbers |

**Helper LLM steps** (query rewriting, reranking, citation checking) use `chat_json` with a
schema. Each falls back to "as if it were off" if the reply is unusable, so a bad helper
reply never fails a question. Lists use one required key per item (`{"1": …, "2": …}`):
with an array, the model sometimes returned an empty list and the step silently did nothing.

**Citation check**: the code splits the answer into cited sentences, the model quotes the
words in the cited excerpt that support each one, and the code checks the quote really is
there and every number in the sentence appears in the excerpt. A citation to an excerpt
that doesn't exist fails on its own.

## Eval (`service/evals/`)

A made-up person's year (37 entries) and 26 questions with known answers. `make eval` measures
retrieval (recall@k, MRR); `make eval-answers` also grades answers with a judge model and checks
the judge against hand-graded answers. Switch features per run: `ARGS="--no-rewrite --rerank"`.

Retrieval results that set the defaults (top_k 8, vector search, qwen2.5:14b):

| Retrieval | recall@3 | recall@8 | MRR | Still missed | Time, 23 questions |
|---|---|---|---|---|---|
| vector only | 0.921 | 0.949 | 0.978 | "how has work gone", "goals" | ~3 s |
| + query rewrite | 0.932 | 0.949 | 1.0 | same | ~1 min |
| **+ rerank (default)** | **0.957** | **0.986** | **1.0** | one entry for "goals" | ~6 min |
| + rewrite + rerank | 0.957 | 0.986 | 1.0 | one entry for "goals" | ~23 min |
| hybrid (vector + FTS5) | 0.898 | 0.944 | 0.891 | worse: keyword noise | ~3 s |

Reranking adds a model call before the answer starts streaming: ~8 s with the 14b model,
~6 s with the default `qwen2.5:7b` reranker (see "Reranker model" below).

**Reranker model** (retrieval eval, which reranks 30 chunks; the app reranks 20):

| Reranker | recall@3 | recall@8 | MRR | Eval s / question |
|---|---|---|---|---|
| qwen2.5:14b | 0.957 | 0.986 | 1.0 | 15.0 |
| **qwen2.5:7b (default)** | 0.921 | **0.986** | 0.978 | **6.2** |
| llama3.1:8b | 0.907 | 0.971 | 0.957 | 7.5 |
| qwen2.5:3b | 0.822 | 0.955 | 0.793 | 3.3 |

Answers with the defaults (rerank + citation check), graded by the judge, vs. before these features:

| Answers | Before | Now |
|---|---|---|
| correct (key points covered) | 0.891 | **1.0** |
| faithful (every claim quotable) | 0.923 | **0.962** |
| cites a right entry | 0.957 | **1.0** |
| refuses the 3 unanswerable questions | 1.0 | 1.0 |
| citation checker agrees with the judge | – | 0.923 |
| time per answer (median) | ~3 s | ~13 s with the 7b reranker (was ~17 s with 14b); first words after ~7–8 s |

The judge itself matches hand grades on 8/8 for correctness and 6/8 for faithfulness.

## Settings (env vars)

| Var | Default |
|---|---|
| `JOURNAL_DATABASE_URL` | `sqlite:///<repo>/journal.db` |
| `OLLAMA_URL` | `http://localhost:11434` |
| `JOURNAL_EMBED_MODEL` | `nomic-embed-text` (after changing it, `POST /v1/reindex`) |
| `JOURNAL_CHAT_MODEL` | `qwen2.5:14b` (`llama3.1:8b` if RAM is tight: faster, less faithful) |
| `JOURNAL_SEARCH` | `vector` (`hybrid` adds FTS5 keyword search; it scored lower on the eval) |
| `JOURNAL_QUERY_REWRITE` | `0` (no gain over rerank on the eval, ~4x slower) |
| `JOURNAL_RERANK` | `1` (best recall on the eval; adds ~6 s before the answer starts) |
| `JOURNAL_RERANK_MODEL` | `qwen2.5:7b` (same recall@8 as the 14b chat model, ~30% faster; `3b` misses too much) |
| `JOURNAL_CITATION_CHECK` | `1` (one extra model call after each answer) |
