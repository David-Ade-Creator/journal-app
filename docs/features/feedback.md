# Feedback buttons (👍 / 👎)

> Rate every answer. Bad answers can become new eval questions.

## Why
The eval only knows the questions we wrote. Real bad answers show what it's missing.

## How it works
1. 👍 saves straight away.
2. 👎 asks "What was wrong?" (optional), then saves.
3. Saved: the question, the answer, the comment and the entries it cited.
4. `make feedback-to-eval` prints the 👎 answers as draft eval questions.

## Where in the code
| File | What |
|---|---|
| `service/app/api/feedback/feedback_api_v1.py` | `POST /v1/feedback`, `GET /v1/feedback?rating=-1` |
| `service/app/service/feedback_service.py` | `save_feedback()`, `list_feedback()` |
| `service/app/models/feedback.py` | the `feedback` table |
| `service/scripts/feedback_to_eval.py` | 👎 → draft eval questions |

## Switch it on / off
Always on.

## Did it help? (eval)
Not measured: it feeds the eval rather than changing answers.

## Tests
`service/tests/app/api/test_feedback_and_stream_api.py` (feedback section)

## Gotchas
Drafts are about your real journal, so rewrite them as questions about the made-up eval
journal before adding them to `service/evals/questions.json`.
