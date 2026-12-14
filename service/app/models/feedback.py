from datetime import datetime
from typing import Literal, Optional

from sqlalchemy import JSON, Column
from sqlmodel import Field, SQLModel

import models


class FeedbackBase(SQLModel):
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    comment: Optional[str] = Field(default=None, max_length=1000)
    entry_uuids: list[str] = Field(default_factory=list, sa_column=Column(JSON))  # entries the answer cited


class FeedbackCreate(FeedbackBase):
    """POST /v1/feedback body."""

    rating: Literal[1, -1]  # 1 = thumbs up, -1 = thumbs down


class Feedback(FeedbackBase, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    rating: int
    created_at: datetime = Field(default_factory=lambda: models.utc_now())


class FeedbackRead(FeedbackBase):
    id: int
    rating: int
    created_at: datetime
