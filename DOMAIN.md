# Journal Domain

## Overview

A private journal you can ask questions about. Everything runs locally: FastAPI + SQLite
(`journal.db`) for storage and search, Ollama for embeddings and answers.

## Architecture

One component, the **data plane** `service/`: it stores entries, keeps a search index, and
answers questions over them with RAG (retrieval-augmented generation). There is no control
plane: indexing happens inside the request that saves an entry, so nothing runs in the background.

```mermaid
graph TD;
    U[Browser / API client] -->|/v1/entries| S[service];
    U -->|/v1/ask, /v1/ask/stream| S;
    U -->|/v1/feedback| S;
    S -->|entries, chunks, vectors, feedback| DB[(journal.db: SQLite + sqlite-vec + FTS5)];
    S -->|embed, chat| O[Ollama: nomic-embed-text, qwen2.5:14b];
```

## Components

### service/
FastAPI service: entry CRUD, question answering, feedback, web page.
- **Technology**: FastAPI, SQLModel, SQLite + sqlite-vec + FTS5, Ollama
- **See**: [DATA-PLANE.md](./DATA-PLANE.md) for APIs, storage and the RAG engine,
  [DATA_FLOW.md](./DATA_FLOW.md) for what happens on save and on ask

## Layout

```
journal-app/
  DOMAIN.md  DATA-PLANE.md  DATA_FLOW.md   docs (start here)
  Makefile                                 domain commands, delegate to service/
  journal.db                               your journal (gitignored)
  tests/e2e/                               real server + real Ollama
  service/
    app/
      main.py                              FastAPI app + routers
      config/                              settings, feature flags, database engine
      api/<feature>/<feature>_api_v1.py     HTTP endpoints (entry, ask, feedback)
      models/                              tables + request/response shapes
      models/rag/journal_qa/               the RAG engine: engine, store, llm, prompt, citations
      service/                             entry + feedback logic used by the APIs
      front_page.html                      the web page
    evals/                                 retrieval + answer quality eval
    scripts/                               one-off tools
    tests/app/{api,service}/               unit tests (fake Ollama)
```

## Commands

```bash
make install        # .venv + dependencies (needs: brew install ollama, ollama pull nomic-embed-text qwen2.5:14b)
make run            # http://127.0.0.1:8000  (API docs at /docs)
make test           # unit tests, fake Ollama, ~1 s
make e2e            # real server + real Ollama, throwaway DB (~1.5 min)
make eval           # retrieval eval; ARGS="--no-rerank" etc. to compare features
make eval-answers   # + answers graded by a judge model
```
