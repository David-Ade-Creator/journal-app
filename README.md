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
uvicorn app.main:app              # keep running; API docs at http://127.0.0.1:8000/docs

# in another terminal
python scripts/journal.py write --title "Long walk"           # opens $EDITOR
echo "Slept badly again." | python scripts/journal.py write   # or pipe text in
python scripts/journal.py write --date 2026-10-31 --title "Halloween"
python scripts/journal.py list
python scripts/journal.py ask "how has my sleep been lately?"
python scripts/journal.py ask "what was I stressed about?" --from 2026-09-01
```

## Test

```bash
pytest                            # fast unit tests, fake AI, no Ollama needed
python scripts/e2e_test.py        # real server + real Ollama, throwaway DB (~1-2 min)
```

## How the RAG works

| Step | Where | What happens |
|---|---|---|
| Index | `POST/PATCH /entries` → `rag.index_entry` | Body is split into ~1200-char chunks; each chunk (with its date and title) is embedded by `nomic-embed-text` and stored in `entrychunk` |
| Retrieve | `/ask` → `rag.search` | Question is embedded; cosine similarity against every chunk (optionally limited by date); top 8 kept |
| Augment | `rag.answer_question` | Chunks go into the prompt as `<excerpt n="1" date="...">`, in date order |
| Generate | `OllamaAI.chat` | `llama3.1:8b` answers from the excerpts only, citing `[n]` |
| Cite | `rag.answer_question` | `[n]` mapped back to entry UUIDs/dates → `sources` (with `cited: true`) |

If Ollama is down when you write, the entry is still saved (`indexed_at: null`) and gets
embedded the next time you `/ask` or `POST /reindex`.

## Settings (env vars)

| Var | Default |
|---|---|
| `JOURNAL_DATABASE_URL` | `sqlite:///./journal.db` |
| `OLLAMA_URL` | `http://localhost:11434` |
| `JOURNAL_EMBED_MODEL` | `nomic-embed-text` (changing it re-embeds everything on next `/ask`) |
| `JOURNAL_CHAT_MODEL` | `llama3.1:8b` (with 64 GB RAM, `qwen2.5:14b` gives better answers) |
| `JOURNAL_API` (CLI only) | `http://127.0.0.1:8000` |
