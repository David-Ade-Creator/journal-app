# Eval

> Measures how well the app finds and answers things, so changes are judged by numbers.

## Why
Without it you can't tell whether a change helped. It's how every default was chosen.

## How it works
1. Builds a throwaway journal: a made-up person's year (37 entries).
2. Asks 26 questions with known answers.
3. **Retrieval:** did the right entries come back? (recall@k, MRR)
4. **Answers** (`--answers`): a judge model grades each answer; the judge is itself checked
   against hand grades.
5. Saves results to `service/evals/results/` and compares with the last run.

## Where in the code
| File | What |
|---|---|
| `service/evals/run.py` | the runner |
| `service/evals/journal.json`, `questions.json` | the dataset |
| `service/evals/judge_checks.json` | hand grades for the judge |

## Switch it on / off
`make eval`, `make eval-answers`. Switch features per run:
`make eval ARGS="--no-rerank --rewrite --search hybrid"`

## Tests
`service/tests/evals/test_eval.py` (runs the whole retrieval eval against a fake Ollama)

## Gotchas
Never touches your real `journal.db`.
