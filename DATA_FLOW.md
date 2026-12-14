# Journal Data Flow

Two journeys: **saving an entry** and **asking a question**. Each has a simple picture
first, then the same journey through the code (file → function).

Paths are under `service/app/`. `engine` = `models/rag/journal_qa/engine.py`,
`store` = `.../store.py`, `llm` = `.../llm.py`, `citations` = `.../citations.py`.

---

## 1. Save an entry

### Simple

```mermaid
flowchart TD
    A[✍️ You write an entry] --> B[💾 Saved to the database]
    B --> C[✂️ Split into chunks<br/>paragraphs, up to ~1200 characters]
    C --> D[🔢 Each chunk becomes a vector<br/>Ollama: nomic-embed-text]
    D --> E[📇 Chunks + vectors stored<br/>and added to the search index]
    B -. Ollama is down .-> F[Entry still saved<br/>indexed on the next question]
```

### Through the code

```mermaid
flowchart TD
    P["front_page.html<br/>Save entry"] -->|POST /v1/entries| A["api/entry/entry_api_v1.py<br/>create_entry()"]
    A --> S["service/entry_service.py<br/>save_and_index()"]
    S --> D1["store.delete_chunks()<br/>old chunks + index rows gone"]
    D1 --> C1["commit: entry saved<br/>indexed_at = None"]
    C1 --> I["store.index()"]
    I --> CT["store.chunk_text()<br/>split the body"]
    CT --> EM["llm.embed() per chunk<br/>'date — title' + chunk text"]
    EM --> U["store.unit()<br/>scale vector to length 1"]
    U --> R["Chunk rows → chunk table"]
    R --> X["store.add_to_index()<br/>chunk_vec (sqlite-vec) + chunk_fts (FTS5)"]
    X --> Z["indexed_at = now<br/>commit"]
    EM -. AIUnavailable .-> W["logged; entry stays<br/>indexed_at = None"]
```

Editing an entry (`PATCH /v1/entries/{uuid}`) takes the same path from `save_and_index()`.

---

## 2. Ask a question

### Simple

```mermaid
flowchart TD
    Q[❓ You ask a question] --> RW{Rewrite into<br/>search queries?}
    RW -- off by default --> S
    RW -- on --> RW2[🤖 LLM adds up to 3 queries] --> S
    S[🔍 Find the 20 closest chunks<br/>sqlite-vec] --> RR[🤖 Rerank: small LLM scores each 0–10<br/>keep the best 8]
    RR --> PR[📝 Prompt: 8 numbered excerpts<br/>in date order]
    PR --> AN[🤖 LLM writes the answer<br/>streamed word by word, cites 1, 2…]
    AN --> CC[✅ Citation check<br/>LLM quotes, code verifies]
    CC --> OUT[📄 Answer + sources<br/>unverified sentences underlined]
    OUT --> FB[👍 / 👎 saved]
```

### Through the code

```mermaid
flowchart TD
    P["front_page.html<br/>Ask"] -->|POST /v1/ask/stream| A["api/ask/ask_api_v1.py<br/>ask_stream()"]
    A --> PREP["engine.prepare()"]
    PREP --> IM["store.index_missing()<br/>embed entries saved while Ollama was down"]
    IM --> RQ["engine.retrieve_with_queries()"]

    subgraph Retrieval
        RQ --> SQ["engine.search_queries()<br/>[rewrite] llm.chat_json()"]
        SQ --> EQ["llm.embed() per query<br/>'search_query:' prefix"]
        EQ --> VS["store.vector_search()<br/>sqlite-vec, date filter inside"]
        VS -. hybrid mode .-> KS["store.keyword_search()<br/>FTS5 / BM25"]
        VS --> FU["store.fuse()<br/>reciprocal rank fusion → top 20"]
        KS -.-> FU
        FU --> LD["store.load()<br/>read only those 20 chunks"]
        LD --> RK["engine.rerank()<br/>[rerank] llm.chat_json(), RERANK_MODEL → keep 8"]
    end

    RK --> NH{any hits?}
    NH -- no --> NE["done: 'no journal entries yet'"]
    NH -- yes --> SA["engine.stream_answer()"]

    subgraph Answering
        SA --> BP["engine.build_prompt()<br/>in_prompt_order(): date order"]
        BP --> EV1["event: sources"]
        EV1 --> CS["llm.chat_stream()"]
        CS --> EV2["event: token … token"]
        EV2 --> FI["engine.finish()"]
        FI --> CN["citations.cited_numbers()<br/>engine.make_sources()"]
        CN --> CK["engine.check_citations()<br/>[citation check]"]
        CK --> SE["citations.cited_sentences()<br/>llm.chat_json(): a quote per sentence"]
        SE --> SU["citations.supported()<br/>quote really there? numbers match?"]
    end

    SU --> EV3["event: done<br/>AskResponse: answer, sources, queries, checks"]
    EV3 --> UI["front_page.html<br/>renders answer, underlines failed checks"]
    UI -->|👍 / 👎 POST /v1/feedback| FBK["service/feedback_service.py<br/>save_feedback()"]
```

`POST /v1/ask` (no streaming) runs the same steps through `engine.ask()` → `engine.answer()`
and returns everything at once.

---

## Rules that hold everywhere

- Steps marked `[...]` can be switched off with env vars (see Settings in [DATA-PLANE.md](./DATA-PLANE.md)).
- If a helper step (rewrite, rerank, citation check) gets an unusable reply from the model,
  the question carries on as if that step were off. It never fails the question.
- If Ollama is down *before* answering starts, you get a 503. If it drops *mid-answer*, the
  stream sends an `error` event.
- More detail on each feature: [docs/features/](./docs/features/README.md).
