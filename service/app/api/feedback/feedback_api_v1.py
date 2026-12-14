from typing import Annotated, Optional

import fastapi
from fastapi import Depends, Query
from sqlmodel import Session

from config import get_session
from models.feedback import Feedback, FeedbackCreate, FeedbackRead
from service.feedback_service import list_feedback, save_feedback

router = fastapi.APIRouter(prefix="/v1/feedback", tags=["feedback"])
SessionDep = Annotated[Session, Depends(get_session)]


@router.post("", response_model=FeedbackRead, status_code=201)
def create_feedback(feedback_in: FeedbackCreate, session: SessionDep) -> Feedback:
    return save_feedback(session, feedback_in)


@router.get("", response_model=list[FeedbackRead])
def get_feedback(
    session: SessionDep,
    rating: Annotated[Optional[int], Query(ge=-1, le=1, description="1 or -1")] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> list[Feedback]:
    return list_feedback(session, rating, limit)
