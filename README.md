# Journal

A private journal you can ask questions about. Everything runs locally:
FastAPI + SQLite (`journal.db`) for storage, Ollama for embeddings and answers.

## Setup (once)

```bash
brew install ollama && brew services start ollama
ollama pull nomic-embed-text      # embeddings (274 MB)
ollama pull llama3.1:8b           # answers (~5 GB)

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
| `JOURNAL_CHAT_MODEL` | `llama3.1:8b` (`qwen2.5:14b` gives better answers if you have the RAM) |
