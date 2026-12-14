"""Turn thumbs-down answers into draft eval questions.

    make feedback-to-eval      (from service/)

Prints one questions.json-style entry per 👎. They reference your real journal,
so they can't go straight into evals/questions.json (which is about a made-up
person): rewrite each as a question about evals/journal.json that fails the same
way, or keep them in a private eval of your own.
"""

import json

from sqlmodel import Session

from config import engine, init_db
from service.feedback_service import list_feedback


def main() -> None:
    init_db()
    with Session(engine) as session:
        bad = list_feedback(session, rating=-1, limit=500)
    drafts = [{
        "id": f"feedback-{f.id}",
        "type": "from-feedback",
        "question": f.question,
        "expected": [],  # fill in: which entries should have been used
        "key_points": [],  # fill in: what a right answer says
        "_bad_answer": f.answer,
        "_comment": f.comment,
    } for f in bad]
    print(json.dumps(drafts, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
