"""Process-local conversation sessions until a durable session store is selected."""

from collections import OrderedDict
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
import logging
from time import monotonic
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from uuid import uuid4
from weakref import WeakSet

from fastapi import HTTPException
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings
from app.schemas.conversation.chat import ConversationExport, StoredConversation, StoredMessage
from app.services.logging import log_event
from app.services.conversation.privacy import redact_personal_data
from app.storage.database import ChatEventRecord, ConversationMessageRecord, ConversationRecord, OperatorTicketRecord


# Retain up to 20 user/assistant turns; the model receives a smaller bounded window.
MAX_MESSAGES = 40
MAX_CACHED_HISTORY_BYTES = 32 * 1024
MAX_CACHED_SESSIONS = 2048


def _bounded_history(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    remaining = MAX_CACHED_HISTORY_BYTES
    kept: list[dict[str, str]] = []
    for message in reversed(messages[-MAX_MESSAGES:]):
        data = message["content"].encode("utf-8")
        if len(data) > remaining:
            if not kept:
                kept.append({**message, "content": data[:remaining].decode("utf-8", errors="ignore")})
            break
        kept.append(message)
        remaining -= len(data)
    return list(reversed(kept))


@dataclass
class Conversation:
    messages: list[dict[str, str]] = field(default_factory=list)
    summary: str = ""
    touched_at: float = field(default_factory=monotonic)
    turn_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    completed: bool = False


class ConversationStore:
    """Temporary in-memory store. Scope prevents customer/admin session crossover."""

    def __init__(
        self,
        *,
        max_sessions: int | None = None,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self._max_sessions = min(
            max_sessions if max_sessions is not None else settings.chat_max_sessions,
            MAX_CACHED_SESSIONS,
        )
        self._session_ttl_seconds = settings.chat_session_ttl_seconds
        self._session_factory = session_factory
        self._turn_sessions: async_sessionmaker[AsyncSession] | None = None
        self._sessions: OrderedDict[tuple[str, str], Conversation] = OrderedDict()
        self._active_durable_turns: set[str] = set()
        _conversation_stores.add(self)

    def configure(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None,
        turn_sessions: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._turn_sessions = turn_sessions

    @property
    def durable(self) -> bool:
        return self._session_factory is not None

    async def list_owned(self, scope: str, limit: int) -> list[StoredConversation]:
        if self._session_factory is None:
            return []
        async with self._session_factory() as session:
            rows = await session.execute(
                select(ConversationRecord.conversation_id, ConversationRecord.touched_at)
                .where(
                    ConversationRecord.scope == scope,
                    ConversationRecord.touched_at >= datetime.now(UTC) - timedelta(seconds=self._session_ttl_seconds),
                )
                .order_by(ConversationRecord.touched_at.desc(), ConversationRecord.conversation_id)
                .limit(limit)
            )
            return [StoredConversation(conversation_id=row.conversation_id, touched_at=row.touched_at) for row in rows]

    async def read_owned(self, conversation_id: str, scope: str | None) -> list[StoredMessage]:
        return (await self.export_owned(conversation_id, scope)).messages

    async def export_owned(self, conversation_id: str, scope: str | None) -> ConversationExport:
        if self._session_factory is not None:
            async with self._session_factory() as session:
                owner = await session.scalar(
                    select(ConversationRecord).where(
                        ConversationRecord.conversation_id == conversation_id,
                        ConversationRecord.scope == scope if scope is not None else (
                            (ConversationRecord.scope == "customer") | ConversationRecord.scope.startswith("customer:")
                        ),
                        ConversationRecord.touched_at >= datetime.now(UTC) - timedelta(seconds=self._session_ttl_seconds),
                    )
                )
                if owner is not None:
                    rows = await session.execute(
                        select(ConversationMessageRecord.role, ConversationMessageRecord.content)
                        .where(ConversationMessageRecord.conversation_id == owner.conversation_id)
                        .order_by(ConversationMessageRecord.id.desc())
                        .limit(MAX_MESSAGES)
                    )
                    return ConversationExport(
                        conversation_id=owner.conversation_id,
                        created_at=owner.created_at,
                        touched_at=owner.touched_at,
                        summary=redact_personal_data(owner.summary),
                        messages=[
                            StoredMessage(role=row.role, content=redact_personal_data(row.content))
                            for row in reversed(rows.all())
                        ],
                    )
        raise HTTPException(status_code=404, detail="Сессия не найдена или истекла.")

    async def delete_owned(self, conversation_id: str, scope: str) -> None:
        if self._session_factory is None:
            raise HTTPException(status_code=503, detail="Хранилище диалогов недоступно.")
        async with self._session_factory() as session:
            owner = await session.scalar(select(ConversationRecord.scope).where(
                ConversationRecord.conversation_id == conversation_id
            ))
        if scope != owner:
            raise HTTPException(status_code=404, detail="Сессия не найдена.")
        async with self.durable_turn(conversation_id), self._session_factory.begin() as session:
            removed = await session.scalar(delete(ConversationRecord).where(
                ConversationRecord.conversation_id == conversation_id,
                ConversationRecord.scope == scope,
            ).returning(ConversationRecord.conversation_id))
            if removed is None:
                raise HTTPException(status_code=404, detail="Сессия не найдена.")
            await session.execute(delete(ChatEventRecord).where(ChatEventRecord.conversation_id == removed))
            await session.execute(delete(OperatorTicketRecord).where(OperatorTicketRecord.conversation_id == removed))
        self._sessions.pop((scope, conversation_id), None)

    async def prune_expired(self) -> None:
        if self._session_factory is None:
            return
        now = datetime.now(UTC)
        async with self._session_factory.begin() as session:
            limit = 500
            for model, column, cutoff in (
                (ConversationRecord, ConversationRecord.touched_at, now - timedelta(seconds=self._session_ttl_seconds)),
                (ChatEventRecord, ChatEventRecord.created_at, now - timedelta(days=settings.chat_analytics_retention_days)),
                (OperatorTicketRecord, OperatorTicketRecord.created_at, now - timedelta(seconds=settings.operator_queue_ttl_seconds)),
            ):
                key = model.__mapper__.primary_key[0]
                expired = select(key).where(column < cutoff).order_by(column, key).limit(limit)
                await session.execute(delete(model).where(key.in_(expired)))

    def schedule_retention(self, resources: AsyncExitStack) -> None:
        async def run() -> None:
            while True:
                try:
                    async with asyncio.timeout(5):
                        await self.prune_expired()
                except Exception as exc:
                    log_event(logging.getLogger(__name__), logging.WARNING, "conversation.retention_failed",
                              error_type=type(exc).__name__)
                await asyncio.sleep(60)

        task = asyncio.create_task(run())

        async def stop() -> None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        resources.push_async_callback(stop)

    @asynccontextmanager
    async def durable_turn(self, conversation_id: str | None) -> AsyncIterator[None]:
        if conversation_id is None or self._turn_sessions is None:
            yield
            return
        busy = HTTPException(
            status_code=409, detail="Диалог уже обрабатывается.", headers={"Retry-After": "1"}
        )
        if conversation_id in self._active_durable_turns:
            raise busy
        self._active_durable_turns.add(conversation_id)
        try:
            async with self._turn_sessions.begin() as session:
                try:
                    async with asyncio.timeout(1):
                        locked = await session.scalar(
                            text("SELECT pg_try_advisory_xact_lock(hashtextextended(:id, 1))"),
                            {"id": conversation_id},
                        )
                except TimeoutError as exc:
                    raise HTTPException(
                        status_code=503, detail="Хранилище диалогов занято.", headers={"Retry-After": "1"}
                    ) from exc
                if not locked:
                    raise busy
                yield
        finally:
            self._active_durable_turns.discard(conversation_id)

    async def validate_existing(self, scope: str, conversation_id: str) -> None:
        if self._session_factory is None:
            self._expire_old_sessions()
            if (scope, conversation_id) in self._sessions:
                return
        else:
            async with self._session_factory() as session:
                record = await session.get(ConversationRecord, conversation_id)
                if record is not None and record.scope == scope and (
                    record.touched_at >= datetime.now(UTC) - timedelta(seconds=self._session_ttl_seconds)
                ):
                    return
        raise HTTPException(status_code=404, detail="Сессия не найдена или истекла.")

    async def hydrate(self, scope: str, conversation_id: str | None) -> None:
        """Restore one durable conversation into the in-memory context cache."""
        if self._session_factory is None or conversation_id is None:
            return
        async with self._session_factory() as session:
            record = await session.get(ConversationRecord, conversation_id)
            if record is None or record.scope != scope:
                self._sessions.pop((scope, conversation_id), None)
                return
            if record.touched_at < datetime.now(UTC) - timedelta(seconds=self._session_ttl_seconds):
                self._sessions.pop((scope, conversation_id), None)
                await session.delete(record)
                await session.commit()
                return
            result = await session.execute(
                select(ConversationMessageRecord.role, ConversationMessageRecord.content)
                .where(ConversationMessageRecord.conversation_id == conversation_id)
                .order_by(ConversationMessageRecord.id.desc())
                .limit(MAX_MESSAGES)
            )
            messages = [
                {"role": row.role, "content": row.content}
                for row in result
            ]
            messages.reverse()
        self._expire_old_sessions()
        if (scope, conversation_id) not in self._sessions:
            self._check_capacity(scope)
        self._sessions[(scope, conversation_id)] = Conversation(
            messages=_bounded_history(messages),
            summary=record.summary[:4096],
            completed=True,
        )
        self._sessions.move_to_end((scope, conversation_id))

    async def persist_turn(
        self,
        scope: str,
        conversation_id: str,
        user_text: str,
        answer: str,
    ) -> None:
        if self._session_factory is None:
            return
        now = datetime.now(UTC)
        try:
            async with self._session_factory() as session:
                async with session.begin():
                    record = await session.get(ConversationRecord, conversation_id)
                    if record is None:
                        record = ConversationRecord(
                            conversation_id=conversation_id,
                            scope=scope,
                            summary="",
                            touched_at=now,
                        )
                        session.add(record)
                        cached: Conversation | None = self._sessions.get((scope, conversation_id))
                        if cached is not None:
                            record.summary = redact_personal_data(cached.summary)
                        await session.flush()
                        if cached is not None:
                            session.add_all([
                                ConversationMessageRecord(
                                    conversation_id=conversation_id,
                                    role=message["role"],
                                    content=redact_personal_data(message["content"]),
                                )
                                for message in cached.messages[-(MAX_MESSAGES - 2):]
                            ])
                            await session.flush()
                    elif record.scope != scope:
                        raise HTTPException(status_code=404, detail="Сессия не найдена или истекла.")
                    record.touched_at = now
                    session.add_all([
                        ConversationMessageRecord(
                            conversation_id=conversation_id,
                            role="user",
                            content=redact_personal_data(user_text),
                        ),
                        ConversationMessageRecord(
                            conversation_id=conversation_id,
                            role="assistant",
                            content=redact_personal_data(answer),
                        ),
                    ])
                    await session.flush()
                    await self._trim_persistent_messages(session, conversation_id)
        except HTTPException:
            raise
        except Exception as exc:
            log_event(
                logging.getLogger("app.services.conversations"),
                logging.WARNING,
                "conversation.persistence_failed",
                error_type=type(exc).__name__,
            )
            raise

    async def persist_compaction(
        self,
        scope: str,
        conversation_id: str,
        summary: str,
        recent_messages: list[dict[str, str]],
    ) -> None:
        if self._session_factory is None:
            return
        async with self._session_factory() as session:
            async with session.begin():
                record = await session.get(ConversationRecord, conversation_id)
                if record is None or record.scope != scope:
                    return
                await session.execute(
                    delete(ConversationMessageRecord).where(
                        ConversationMessageRecord.conversation_id == conversation_id
                    )
                )
                session.add_all([
                    ConversationMessageRecord(
                        conversation_id=conversation_id,
                        role=message["role"],
                        content=redact_personal_data(message["content"]),
                    )
                    for message in recent_messages[-MAX_MESSAGES:]
                ])
                record.summary = redact_personal_data(summary)
                record.touched_at = datetime.now(UTC)

    @staticmethod
    async def _trim_persistent_messages(
        session: AsyncSession,
        conversation_id: str,
    ) -> None:
        expired_ids = (
            select(ConversationMessageRecord.id)
            .where(ConversationMessageRecord.conversation_id == conversation_id)
            .order_by(ConversationMessageRecord.id.desc())
            .offset(MAX_MESSAGES)
        )
        await session.execute(
            delete(ConversationMessageRecord)
            .where(ConversationMessageRecord.id.in_(expired_ids))
            .execution_options(synchronize_session=False)
        )

    def _check_capacity(self, scope: str) -> None:
        reserve = self._max_sessions // 4 if scope == "customer" else 0
        worker_reserve = MAX_CACHED_SESSIONS // 4 if scope == "customer" else 0
        worker_sessions = 0
        for store in _conversation_stores:
            store._expire_old_sessions()
            worker_sessions += len(store._sessions)
        if (
            len(self._sessions) >= self._max_sessions - reserve
            or worker_sessions >= MAX_CACHED_SESSIONS - worker_reserve
        ):
            raise HTTPException(
                status_code=503,
                detail="Сервис временно не может создать новую сессию. Повторите позже.",
                headers={"Retry-After": "5"},
            )

    def start_or_load(
        self, scope: str, conversation_id: str | None, initial_messages: list[dict[str, str]]
    ) -> tuple[str, list[dict[str, str]]]:
        self._expire_old_sessions()
        if conversation_id is None:
            self._check_capacity(scope)
            conversation_id = str(uuid4())
            self._sessions[(scope, conversation_id)] = Conversation(
                messages=_bounded_history(initial_messages)
            )
        session = self._sessions.get((scope, conversation_id))
        if session is None:
            raise HTTPException(status_code=404, detail="Сессия не найдена или истекла.")
        session.touched_at = monotonic()
        self._sessions.move_to_end((scope, conversation_id))
        return conversation_id, list(session.messages)

    def append_turn(self, scope: str, conversation_id: str, user_text: str, answer: str) -> None:
        session = self._sessions.get((scope, conversation_id))
        if session is None:
            raise HTTPException(status_code=404, detail="Сессия не найдена или истекла.")
        session.messages.extend([
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": answer},
        ])
        session.messages = _bounded_history(session.messages)
        session.completed = True
        session.touched_at = monotonic()
        self._sessions.move_to_end((scope, conversation_id))

    def get_summary(self, scope: str, conversation_id: str) -> str:
        session = self._sessions.get((scope, conversation_id))
        if session is None:
            raise HTTPException(
                status_code=404, detail="Сессия не найдена или истекла."
            )
        return session.summary

    def compact_history(
        self,
        scope: str,
        conversation_id: str,
        summary: str,
        recent_messages: list[dict[str, str]],
    ) -> None:
        session = self._sessions.get((scope, conversation_id))
        if session is None:
            raise HTTPException(
                status_code=404, detail="Сессия не найдена или истекла."
            )
        session.summary = summary[:4096]
        session.messages = _bounded_history(recent_messages)
        session.touched_at = monotonic()
        self._sessions.move_to_end((scope, conversation_id))

    @asynccontextmanager
    async def serialize_turn(self, scope: str, conversation_id: str) -> AsyncIterator[None]:
        session = self._sessions.get((scope, conversation_id))
        if session is None:
            raise HTTPException(status_code=404, detail="Сессия не найдена или истекла.")
        await session.turn_lock.acquire()
        try:
            if self._sessions.get((scope, conversation_id)) is not session:
                raise HTTPException(status_code=404, detail="Сессия не найдена или истекла.")
            session.touched_at = monotonic()
            self._sessions.move_to_end((scope, conversation_id))
            yield
        finally:
            session.turn_lock.release()

    def _expire_old_sessions(self) -> None:
        now = monotonic()
        # Ordered by most recent touch; expired sessions form a contiguous prefix.
        while self._sessions:
            key, session = next(iter(self._sessions.items()))
            if now - session.touched_at <= self._session_ttl_seconds:
                break
            del self._sessions[key]

    def discard_unfinished(self, scope: str, conversation_id: str) -> None:
        key = (scope, conversation_id)
        session = self._sessions.get(key)
        if session is not None and not session.completed:
            del self._sessions[key]


_conversation_stores: WeakSet[ConversationStore] = WeakSet()
conversation_store = ConversationStore()
