from datetime import UTC, datetime, timedelta
import logging
import re

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.base import RepositoryResult, not_configured
from app.services.conversation.privacy import redact_personal_data
from app.services.logging import log_event
from app.storage.database import ChatEventRecord


logger = logging.getLogger("app.repositories.analytics")


class AnalyticsRepository:
    """Contract for aggregate analytics over anonymized assistant conversations."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self._session_factory = session_factory

    def configure(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None,
    ) -> None:
        self._session_factory = session_factory

    async def record_chat_turn(
        self,
        scope: str,
        conversation_id: str,
        user_text: str,
        assistant_text: str,
    ) -> None:
        if self._session_factory is None:
            return
        try:
            async with self._session_factory() as session:
                session.add(ChatEventRecord(
                    scope=scope,
                    conversation_id=conversation_id,
                    user_text=redact_personal_data(user_text),
                    assistant_text=redact_personal_data(assistant_text),
                ))
                await session.commit()
        except SQLAlchemyError as exc:
            log_event(
                logger,
                logging.WARNING,
                "repository.analytics_event_persist_failed",
                error_type=type(exc).__name__,
            )

    async def summarize_questions(self, period: str = "") -> RepositoryResult:
        if self._session_factory is None:
            return not_configured("analytics", "summarize_questions")
        since = _period_start(period)
        async with self._session_factory() as session:
            result = await session.execute(
                select(
                    ChatEventRecord.user_text,
                    func.count(ChatEventRecord.id).label("frequency"),
                    func.max(ChatEventRecord.created_at).label("last_seen"),
                )
                .where(
                    ChatEventRecord.scope == "customer",
                    ChatEventRecord.created_at >= since,
                    ChatEventRecord.user_text != "",
                )
                .group_by(ChatEventRecord.user_text)
                .order_by(func.count(ChatEventRecord.id).desc())
                .limit(20)
            )
        questions = [
            {
                "question": _normalize_question(row.user_text),
                "frequency": row.frequency,
                "last_seen": row.last_seen.isoformat() if row.last_seen else None,
            }
            for row in result
        ]
        return RepositoryResult(
            configured=True,
            data={
                "period": period or "30d",
                "since": since.isoformat(),
                "question_count": len(questions),
                "questions": questions,
                "source": "postgresql_anonymized_chat_events",
            },
        )


def _period_start(period: str) -> datetime:
    value = period.strip().casefold()
    if value.endswith("d") and value[:-1].isdigit():
        days = max(1, min(int(value[:-1]), 3650))
    else:
        days = 30
    return datetime.now(UTC) - timedelta(days=days)


def _normalize_question(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


analytics_repository = AnalyticsRepository()
