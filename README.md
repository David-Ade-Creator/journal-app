# Journal

A private journal you can ask questions about. Everything runs locally:
FastAPI + SQLite (`journal.db`) for storage, Ollama for embeddings and answers.

## Setup (once)

```bash
brew install ollama && brew services start ollama
ollama pull nomic-embed-text      # embeddings (274 MB)
ollama pull qwen2.5:14b           # answers + eval judge (~9 GB; llama3.1:8b works on smaller machines)
make install
```

## Use it

```bash
make run                          # then open http://127.0.0.1:8000  (API docs at /docs)
```

## Test

```bash
make test                         # fast, fake Ollama
make e2e                          # real server + real Ollama, throwaway DB (~1 min)
```

## Eval

```bash
make eval                         # retrieval: did the right entries come back? (~3 s)
make eval-answers                 # + answers graded by a judge model (~3 min)
make -C service feedback-to-eval  # 👎 answers from the page, as draft eval questions
```

Runs against a made-up person's year (`service/evals/journal.json`, 37 entries) and 26 questions
with known answers (`service/evals/questions.json`). Results go to `service/evals/results/` and
each run is compared with the previous one. Never touches `journal.db`.

## Layout (as in insights-discovery)

| Path | What's in it |
|---|---|
| `service/app/main.py` | The FastAPI app and the web page at `/` |
| `service/app/api/<feature>/` | HTTP endpoints, all under `/v1`: `entries`, `ask`, `ask/stream`, `reindex`, `feedback` |
| `service/app/config/` | Settings (env vars) and the database engine |
| `service/app/models/` | Tables (`Entry`, `Chunk`, `Feedback`) and request/response shapes |
| `service/app/models/rag/journal_qa/` | The RAG engine: `llm.py` (Ollama), `store.py` (chunks + search index), `engine.py` (asking), `prompt.py`, `citations.py` |
| `service/app/service/` | Saving and deleting entries, saving feedback |
| `service/evals/` | The eval harness and dataset |
| `service/tests/`, `tests/e2e/` | Unit tests, end-to-end test |

## Settings (env vars)

| Var | Default |
|---|---|
| `JOURNAL_DATABASE_URL` | `sqlite:///<repo>/journal.db` |
| `OLLAMA_URL` | `http://localhost:11434` |
| `JOURNAL_EMBED_MODEL` | `nomic-embed-text` (after changing it, `POST /v1/reindex`) |
| `JOURNAL_SEARCH` | `vector` (sqlite-vec); `hybrid` adds FTS5 keyword search, fused with RRF; `keyword` is FTS5 only |
| `JOURNAL_QUERY_REWRITE` | `0`; `1` = the model adds up to 3 search queries per question |
| `JOURNAL_RERANK` | `1`: the model re-orders the top 20 chunks before the best 8 are kept (~10 s) |
| `JOURNAL_CITATION_CHECK` | `1`: each cited sentence is checked against its excerpt; the page underlines the ones that fail |
| `JOURNAL_CHAT_MODEL` | `qwen2.5:14b` (`llama3.1:8b` if RAM is tight: faster, less faithful) |
