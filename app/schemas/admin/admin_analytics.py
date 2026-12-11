"""Typed contracts for administrator chat analytics."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class QuestionAnalyticsItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    frequency: int = Field(ge=1)
    last_seen: datetime | None


class QuestionAnalyticsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    period: str
    since: datetime
    question_count: int = Field(ge=0)
    questions: list[QuestionAnalyticsItem]
    source: str
