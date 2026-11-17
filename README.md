# Journal

A private journal you can ask questions about. Everything runs locally:
FastAPI + SQLite (`journal.db`) for storage, Ollama for embeddings and answers.

## Setup (once)

```bash
brew install ollama && brew services start ollama
ollama pull nomic-embed-text      # embeddings (274 MB)
ollama pull qwen2.5:14b           # answers + eval judge (~9 GB; llama3.1:8b works on smaller machines)

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Use it

```bash
uvicorn app.main:app              # then open http://127.0.0.1:8000  (API docs at /docs)
```

## Test

```bash
pytest                            # fast, fake Ollama
python scripts/e2e_test.py        # real server + real Ollama, throwaway DB (~1 min)
```

## Eval

```bash
python -m evals.run               # retrieval: did the right entries come back? (~3 s)
python -m evals.run --answers     # + answers graded by a judge model (~3 min)
```

Runs against a made-up person's year (`evals/journal.json`, 37 entries) and 26 questions with
known answers (`evals/questions.json`): facts, dates, names, change-over-time, lists, a date-filtered
one and three the journal can't answer. Results go to `evals/results/` and each run is compared with
the previous one. Never touches `journal.db`.

| Metric | Meaning |
|---|---|
| `recall@k` | share of the entries a question needs that are in the first k chunks |
| `mrr` | 1 / rank of the first right entry, averaged (1.0 = always the top match) |
| `correct` | share of the question's key points the answer covers (0 if it contradicts one) |
| `faithful` | share of answers whose every claim the judge could quote from the excerpts |
| `cites_expected` | answer cites at least one of the right entries |
| `refuses_unanswerable` / `false_refusals` | says "not found" when it should / when it shouldn't |
| `judge_agrees_*` | how often the judge matches hand grades in `evals/judge_checks.json`; if low, distrust `correct`/`faithful` |

The judge defaults to the chat model; set `JOURNAL_JUDGE_MODEL` to a stronger one for scores you can trust more.

## How it works

| File | What's in it |
|---|---|
| `app/models.py` | Two tables (`Entry`, and `Chunk` holding each piece's embedding) plus the API's request/response shapes |
| `app/main.py` | HTTP endpoints: CRUD on `/entries`, `/ask`, `/reindex`, and the web page at `/` |
| `app/rag.py` | `ollama()` / `embed()` / `chat()`, then `chunk_text()` + `index()` (save side) and `ask()` (question side) |
| `app/static/index.html` | The web page |

**Saving** an entry stores it, splits the body into chunks (paragraphs packed up to ~1200 chars; most
entries are one chunk), and embeds each chunk with the entry's date and title in front.
If Ollama is down the entry is still saved (`indexed_at: null`) and is embedded on the next `/ask`.

**Asking** embeds the question, scores every chunk by cosine similarity, takes the best `top_k`
(default 8), puts them in the prompt as numbered `<excerpt>`s in date order, and asks the model to
answer only from them and cite `[n]`. Citations are mapped back to entries as `sources`.

## Settings (env vars)

| Var | Default |
|---|---|
| `JOURNAL_DATABASE_URL` | `sqlite:///./journal.db` |
| `OLLAMA_URL` | `http://localhost:11434` |
| `JOURNAL_EMBED_MODEL` | `nomic-embed-text` (after changing it, `POST /reindex`) |
| `JOURNAL_CHAT_MODEL` | `qwen2.5:14b` (`llama3.1:8b` if RAM is tight: faster, less faithful) |
