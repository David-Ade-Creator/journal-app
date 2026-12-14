# Journal

A private journal you can ask questions about. Everything runs locally: FastAPI + SQLite
for storage and search, Ollama for embeddings and answers.

## Setup (once)

```bash
brew install ollama && brew services start ollama
ollama pull nomic-embed-text      # embeddings (274 MB)
ollama pull qwen2.5:14b           # answers + eval judge (~9 GB; llama3.1:8b works on smaller machines)
ollama pull qwen2.5:7b            # reranking (~4.7 GB)
make install
```

## Use it

```bash
make run                          # then open http://127.0.0.1:8000  (API docs at /docs)
```

## Docs

- [DOMAIN.md](./DOMAIN.md): what it is, layout, commands
- [DATA_FLOW.md](./DATA_FLOW.md): flowcharts of saving an entry and asking a question, through the code
- [DATA-PLANE.md](./DATA-PLANE.md): APIs, storage, the RAG engine, eval results, settings
- [docs/features/](./docs/features/README.md): one page per feature
- [service/README.md](./service/README.md): developing the service
