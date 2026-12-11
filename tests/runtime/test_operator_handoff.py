from datetime import UTC, datetime, timedelta

import pytest

from app.schemas.conversation.operator import OperatorRequest
from app.services.conversation.operator_handoff import HandoffQueueFull, InMemoryOperatorQueue


async def test_queue_creates_local_ticket_and_masks_identifiers():
    queue = InMemoryOperatorQueue()
    ticket = await queue.create(OperatorRequest(
        reason="Нужна помощь, мой ИНН 7707083893, телефон +7 (900) 123-45-67",
        conversation_id="conversation-1",
    ))

    assert ticket.status == "queued_local"
    assert ticket.conversation_id == "conversation-1"
    assert "7707083893" not in ticket.reason
    assert "+7 (900) 123-45-67" not in ticket.reason
    assert ticket in await queue.list_pending()


async def test_queue_rejects_when_full_without_dropping_existing_ticket():
    queue = InMemoryOperatorQueue(max_items=1)
    first = await queue.create(OperatorRequest(reason="Перезвоните по заказу"))

    with pytest.raises(HandoffQueueFull):
        await queue.create(OperatorRequest(reason="Нужна консультация"))

    assert await queue.list_pending() == [first]


async def test_queue_acceptance_releases_capacity_and_retains_status() -> None:
    queue = InMemoryOperatorQueue(max_items=1)
    first = await queue.create(
        OperatorRequest(reason="Первый запрос", conversation_id="dialog")
    )
    assert (await queue.accept(first.ticket_id)).status == "accepted"
    assert await queue.list_pending() == []
    second = await queue.create(OperatorRequest(reason="Другой запрос"))
    assert await queue.list_pending() == [second]
    original = await queue.get_pending(first.ticket_id)
    assert original is not None
    assert original.status == "accepted"


async def test_queue_expires_old_items():
    current_time = datetime(2026, 10, 24, tzinfo=UTC)
    queue = InMemoryOperatorQueue(
        ttl_seconds=60,
        clock=lambda: current_time,
    )
    ticket = await queue.create(OperatorRequest(reason="Помощь с выбором"))
    current_time += timedelta(seconds=61)

    assert await queue.list_pending() == []
    assert ticket.status == "queued_local"


async def test_public_queue_keeps_capacity_for_account_tickets() -> None:
    queue = InMemoryOperatorQueue(max_items=2)
    guest = OperatorRequest(reason="Первый запрос", conversation_id="public-dialog")
    other = OperatorRequest(reason="Второй запрос", conversation_id="other-dialog")
    await queue.create(guest, guest=True)
    with pytest.raises(HandoffQueueFull):
        await queue.create(other, guest=True)
    assert (await queue.create(other)).conversation_id == "other-dialog"


async def test_active_dialog_reuses_ticket_even_when_queue_is_full() -> None:
    queue: InMemoryOperatorQueue = InMemoryOperatorQueue(max_items=1)
    first = await queue.create(OperatorRequest(reason="Первый запрос", conversation_id="dialog"))
    second = await queue.create(OperatorRequest(reason="Повторный запрос", conversation_id="dialog"))
    assert first.ticket_id == second.ticket_id
    assert len(await queue.list_pending()) == 1


async def test_postgres_queue_serializes_admission_and_reuses_expired_slot() -> None:
    import asyncio
    import os
    from uuid import uuid4

    from app.storage.database import create_database, initialize_database

    url: str = os.getenv("TEST_POSTGRES_URL", "")
    if not url:
        pytest.skip("Requires a disposable TEST_POSTGRES_URL")
    a, first_engine = create_database(url)
    b, second_engine = create_database(url)
    now = datetime(2100, 1, 1, tzinfo=UTC)
    first = InMemoryOperatorQueue(max_items=1, ttl_seconds=60, clock=lambda: now, session_factory=a)
    second = InMemoryOperatorQueue(max_items=1, ttl_seconds=60, clock=lambda: now, session_factory=b)
    request = OperatorRequest(reason="Запрос оператора", conversation_id=uuid4().hex)
    other = OperatorRequest(reason="Другой запрос", conversation_id=uuid4().hex)
    try:
        await initialize_database(first_engine, url)
        results = await asyncio.gather(first.create(request), second.create(other), return_exceptions=True)
        assert sum(isinstance(result, HandoffQueueFull) for result in results) == 1
        pending = await first.list_pending()
        assert len(pending) == 1
        repeated = await second.create(OperatorRequest(reason="Повтор", conversation_id=pending[0].conversation_id))
        assert repeated.ticket_id == pending[0].ticket_id
        assert (await first.accept(repeated.ticket_id)).status == "accepted"
        assert await second.list_pending() == []
        next_request = request if repeated.conversation_id == other.conversation_id else other
        new_ticket = await second.create(next_request)
        assert new_ticket.ticket_id != repeated.ticket_id
        accepted = await second.get_pending(repeated.ticket_id)
        assert accepted is not None
        assert accepted.status == "accepted"
        now += timedelta(seconds=61)
        assert (await second.create(other)).ticket_id != new_ticket.ticket_id
    finally:
        await first_engine.dispose()
        await second_engine.dispose()
