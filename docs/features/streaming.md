# Streaming answers

> The answer appears word by word as the model writes it.

## Why
An answer takes 10–20 s. Watching it appear feels much faster than staring at a spinner.

## How it works
1. Search and reranking run first (before the stream starts).
2. The server sends Server-Sent Events:
   - `sources`: the excerpts the model is reading
   - `token`: each piece of text, as it's written
   - `done`: the full answer, sources and citation checks
   - `error`: if the model drops mid-answer
3. The page adds each token to the answer as it arrives.

## Where in the code
| File | What |
|---|---|
| `service/app/api/ask/ask_api_v1.py` | `POST /v1/ask/stream`, `sse()` |
| `service/app/models/rag/journal_qa/engine.py` | `prepare()`, `stream_answer()` |
| `service/app/models/rag/journal_qa/llm.py` | `chat_stream()` (Ollama streams one JSON line per piece) |
| `service/app/front_page.html` | `askStream()` reads the events |

## Switch it on / off
Always on in the page. `POST /v1/ask` still returns everything at once.

## Did it help? (eval)
No quality change (same prompt, same model). First words appear after ~8–10 s instead of
waiting ~17 s for the whole answer.

## Tests
`service/tests/app/api/test_feedback_and_stream_api.py` (streaming section)

## Gotchas
Retrieval happens *before* streaming, so "Ollama is down" is still a normal 503, and the
stream never touches the database.
