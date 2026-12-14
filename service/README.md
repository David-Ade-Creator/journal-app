# journal service

FastAPI data plane: entries, search index, RAG question answering, feedback. See
`../DOMAIN.md` and `../DATA-PLANE.md` for the architecture.

## Run and test (from this folder)

```bash
make run-local                    # uvicorn with reload, imports from ./app (PYTHONPATH=app)
make test                         # unit tests with a fake Ollama (tests/fixtures/fake_ollama.py)
make eval                         # retrieval eval against real Ollama
make eval-answers                 # + judged answers (slow)
make eval ARGS="--no-rerank --no-rewrite"   # measure a feature by switching it off
make feedback-to-eval             # 👎 answers as draft eval questions
```

## Conventions

- Imports are rooted at `app/` (`from models.entry import Entry`), as in insights-discovery.
- Endpoints: `app/api/<feature>/<feature>_api_v1.py`, routes prefixed `/v1`.
- All model calls go through `models/rag/journal_qa/llm.py`; all prompts live in `prompt.py`.
- Feature flags are read at call time (`config.RERANK`), so tests and the eval can switch them.
- Chunks are only deleted through `store.delete_chunks()`, which keeps the search index in step.
- A new retrieval or prompt change gets an eval run before it becomes a default.
- Every new feature gets a page in `../docs/features/` (copy `TEMPLATE.md`) and, if it
  changes a flow, an update to `../DATA_FLOW.md`.
