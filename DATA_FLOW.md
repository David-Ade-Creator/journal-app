# Journal Data Flow

## Save an entry

```
Write entry
    ↓
Save to database                 your writing is safe from here on
    ↓
Split into chunks                paragraphs glued together up to ~1200 characters
    ↓
Turn each chunk into a vector    Ollama, nomic-embed-text
    ↓
Store chunks + vectors           chunk table + search index (chunk_vec, chunk_fts)
```

If Ollama is down, the entry is still saved and gets indexed on the next question.

## Ask a question

```
Question
    ↓
Rewrite into search queries      LLM: "how has work gone?" → "Atlas launch"…  (off by default)  [rewrite]
    ↓
Find the closest chunks          sqlite-vec, one search per query, merged
    ↓
Rerank the shortlist             LLM scores 20 chunks 0–10, keep the best 8                [rerank]
    ↓
Build the prompt                 the 8 chunks as numbered excerpts, in date order
    ↓
LLM writes the answer            streamed to the page word by word, cites [1], [2]…
    ↓
Check the citations              LLM quotes the source of each cited sentence,              [citation check]
                                 code verifies the quote and the numbers
    ↓
Answer + sources + checks        unverified sentences are underlined on the page
    ↓
👍 / 👎                          saved; 👎 answers can become new eval questions
```

Steps marked `[...]` can be switched off (see Settings in [DATA-PLANE.md](./DATA-PLANE.md)).
If one of them gets an unusable reply from the model, the question carries on as if it were off.
