"""Bounded, process-local queue used until a CRM/helpdesk adapter exists."""

import asyncio
from collections import OrderedDict
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from fastapi import HTTPException
from app.config import settings
from app.enums import OperatorStatus
from app.schemas.conversation.chat import StoredMessage
from app.storage.database import OperatorTicketRecord
from app.schemas.conversation.operator import OperatorRequest, OperatorTicket
from app.services.conversation.privacy import redact_personal_data
from app.services.conversation.conversations import conversation_store
from app.shop_context import for_shop
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


class HandoffQueueFull(RuntimeError):
    """Raised instead of dropping a pending request when the local queue is full."""


class InMemoryOperatorQueue:
    def __init__(
        self,
        *,
        max_items: int | None = None,
        ttl_seconds: int | None = None,
        clock: Callable[[], datetime] | None = None,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        operator_enabled: bool | None = None,
    ) -> None:
        self._max_items = (
            max_items if max_items is not None else settings.operator_queue_max_items
        )
        effective_ttl = (
            ttl_seconds
            if ttl_seconds is not None
            else settings.operator_queue_ttl_seconds
        )
        self._ttl = timedelta(seconds=effective_ttl)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._session_factory = session_factory
        self._operator_enabled = operator_enabled
        self._tickets: OrderedDict[str, OperatorTicket] = OrderedDict()
        self._lock = asyncio.Lock()

    def configure(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None,
    ) -> None:
        self._session_factory = session_factory

    async def create(self, request: OperatorRequest, *, guest: bool = False) -> OperatorTicket:
        limit = self._max_items - max(1, self._max_items // 4) if guest else self._max_items
        if self._session_factory is not None:
            return self._present(await self._create_persistent(request, limit=limit))
        async with self._lock:
            now = self._clock()
            self._expire(now)
            if request.conversation_id is not None:
                for existing in self._tickets.values():
                    if existing.conversation_id == request.conversation_id:
                        return self._present(existing)
            waiting = sum(
                ticket.status == OperatorStatus.QUEUED_LOCAL
                for ticket in self._tickets.values()
            )
            if waiting >= limit:
                raise HandoffQueueFull("Временная очередь обращений заполнена.")
            ticket = OperatorTicket(
                ticket_id=uuid4().hex,
                reason=redact_personal_data(request.reason),
                conversation_id=request.conversation_id,
                created_at=now,
            )
            self._tickets[ticket.ticket_id] = ticket
            return self._present(ticket)

    async def get_pending(self, ticket_id: str) -> OperatorTicket | None:
        if self._session_factory is None:
            async with self._lock:
                self._expire(self._clock())
                ticket = self._tickets.get(ticket_id)
                return self._present(ticket) if ticket is not None else None
        async with self._session_factory() as session:
            row = await session.get(OperatorTicketRecord, ticket_id)
            if row is None or row.created_at < self._clock() - self._ttl:
                return None
            return self._present(
                OperatorTicket.model_validate(row, from_attributes=True)
            )

    async def list_pending(self, *, limit: int = 100) -> list[OperatorTicket]:
        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        if self._session_factory is not None:
            return await self._list_persistent(limit)
        async with self._lock:
            self._expire(self._clock())
            pending = [
                self._present(ticket)
                for ticket in self._tickets.values()
                if ticket.status == OperatorStatus.QUEUED_LOCAL
            ]
            return list(reversed(pending[-limit:]))

    async def accept(self, ticket_id: str) -> OperatorTicket:
        if self._session_factory is None:
            async with self._lock:
                self._expire(self._clock())
                ticket = self._require_waiting(self._tickets.get(ticket_id))
                accepted = ticket.model_copy(update={"status": OperatorStatus.ACCEPTED})
                self._tickets[ticket_id] = accepted
                return self._present(accepted)
        async with self._session_factory() as session, session.begin():
            row = await session.get(
                OperatorTicketRecord, ticket_id, with_for_update=True
            )
            ticket = (
                OperatorTicket.model_validate(row, from_attributes=True)
                if row is not None and row.created_at >= self._clock() - self._ttl
                else None
            )
            accepted = self._require_waiting(ticket).model_copy(
                update={"status": OperatorStatus.ACCEPTED}
            )
            assert row is not None
            row.status = OperatorStatus.ACCEPTED.value
            return self._present(accepted)

    @staticmethod
    def _require_waiting(ticket: OperatorTicket | None) -> OperatorTicket:
        if ticket is None:
            raise HTTPException(
                status_code=404, detail="Заявка не найдена или истекла."
            )
        if ticket.status != OperatorStatus.QUEUED_LOCAL:
            raise HTTPException(status_code=409, detail="Заявка уже принята.")
        return ticket

    def _present(self, ticket: OperatorTicket) -> OperatorTicket:
        if ticket.status == OperatorStatus.ACCEPTED:
            return ticket.model_copy(update={"message": "Оператор принял обращение."})
        enabled = (
            self._operator_enabled
            if self._operator_enabled is not None
            else bool(settings.operator_api_key)
        )
        if enabled:
            return ticket.model_copy(
                update={"message": "Обращение сохранено и ожидает оператора."}
            )
        return ticket

    def _expire(self, now: datetime) -> None:
        expiry = now - self._ttl
        while self._tickets:
            ticket_id, ticket = next(iter(self._tickets.items()))
            if ticket.created_at >= expiry:
                break
            del self._tickets[ticket_id]

    async def _create_persistent(self, request: OperatorRequest, *, limit: int) -> OperatorTicket:
        session_factory = self._session_factory
        if session_factory is None:
            raise RuntimeError("Persistent operator queue is not configured.")
        async with session_factory() as session:
            async with session.begin():
                await session.execute(text("SELECT pg_advisory_xact_lock(731942, 1)"))
                now = self._clock()
                await self._delete_expired(session, now)
                if request.conversation_id is not None:
                    existing = await session.scalar(
                        select(OperatorTicketRecord)
                        .where(
                            OperatorTicketRecord.conversation_id
                            == request.conversation_id
                        )
                        .order_by(OperatorTicketRecord.created_at.desc())
                        .limit(1)
                    )
                    if existing is not None:
                        return OperatorTicket.model_validate(
                            existing, from_attributes=True
                        )
                count = await session.scalar(
                    select(func.count(OperatorTicketRecord.ticket_id)).where(
                        OperatorTicketRecord.status == OperatorStatus.QUEUED_LOCAL.value
                    )
                )
                if count is not None and count >= limit:
                    raise HandoffQueueFull("Временная очередь обращений заполнена.")
                ticket = OperatorTicket(
                    ticket_id=uuid4().hex,
                    reason=redact_personal_data(request.reason),
                    conversation_id=request.conversation_id,
                    created_at=now,
                )
                session.add(
                    OperatorTicketRecord(
                        ticket_id=ticket.ticket_id,
                        status=ticket.status.value,
                        reason=ticket.reason,
                        conversation_id=ticket.conversation_id,
                        created_at=ticket.created_at,
                    )
                )
                return ticket

    async def _list_persistent(self, limit: int) -> list[OperatorTicket]:
        session_factory = self._session_factory
        if session_factory is None:
            raise RuntimeError("Persistent operator queue is not configured.")
        async with session_factory() as session:
            async with session.begin():
                await session.execute(text("SELECT pg_advisory_xact_lock(731942, 1)"))
                await self._delete_expired(session, self._clock())
                result = await session.execute(
                    select(OperatorTicketRecord)
                    .where(
                        OperatorTicketRecord.status == OperatorStatus.QUEUED_LOCAL.value
                    )
                    .order_by(OperatorTicketRecord.created_at.desc())
                    .limit(limit)
                )
                return [
                    self._present(
                        OperatorTicket.model_validate(row, from_attributes=True)
                    )
                    for row in result.scalars().all()
                ]

    async def _delete_expired(self, session: AsyncSession, now: datetime) -> None:
        await session.execute(
            delete(OperatorTicketRecord).where(
                OperatorTicketRecord.created_at < now - self._ttl
            )
        )


operator_handoff_queue = InMemoryOperatorQueue()


async def read_ticket_history(ticket_id: str) -> list[StoredMessage]:
    ticket = await for_shop(
        operator_handoff_queue, lambda shop: shop.operator_queue
    ).get_pending(ticket_id)
    if ticket is None or ticket.conversation_id is None:
        raise HTTPException(status_code=404, detail="Заявка или диалог не найдены.")
    return await for_shop(
        conversation_store, lambda shop: shop.conversations
    ).read_owned(ticket.conversation_id, None)
