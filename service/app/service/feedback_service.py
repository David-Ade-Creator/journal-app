"""Thumbs up / down on answers. Thumbs-down answers are candidates for new eval
questions (scripts/feedback_to_eval.py)."""

from typing import Optional

from sqlmodel import Session, select

from models.feedback import Feedback, FeedbackCreate


def save_feedback(session: Session, feedback_in: FeedbackCreate) -> Feedback:
    feedback = Feedback.model_validate(feedback_in)
    session.add(feedback)
    session.commit()
    session.refresh(feedback)
    return feedback


def list_feedback(session: Session, rating: Optional[int] = None, limit: int = 50) -> list[Feedback]:
    stmt = select(Feedback)
    if rating is not None:
        stmt = stmt.where(Feedback.rating == rating)
    return list(session.exec(stmt.order_by(Feedback.created_at.desc()).limit(limit)).all())
