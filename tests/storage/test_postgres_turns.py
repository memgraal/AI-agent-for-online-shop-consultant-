import asyncio
from datetime import UTC, datetime, timedelta
import os
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import select

from app.services.conversation.conversations import ConversationStore
from app.storage.database import (
    ChatEventRecord, OperatorTicketRecord, create_database, initialize_database,
)


@pytest.mark.asyncio
async def test_workers_reject_busy_turn_and_read_committed_history_after_retry() -> None:
    url: str = os.getenv("TEST_POSTGRES_URL", "")
    if not url:
        pytest.skip("Requires a disposable TEST_POSTGRES_URL")
    sessions, engine = create_database(url)
    locks, lock_engine = create_database(url)
    first: ConversationStore = ConversationStore()
    second: ConversationStore = ConversationStore()
    first.configure(sessions, locks)
    second.configure(sessions, locks)
    cid: str = str(uuid4())
    async def read_next_turn() -> list[str]:
        async with second.durable_turn(cid):
            await second.hydrate("customer", cid)
            _, messages = second.start_or_load("customer", cid, [])
            return [message["content"] for message in messages]

    try:
        await initialize_database(engine, url)
        async with first.durable_turn(cid):
            with pytest.raises(HTTPException) as busy:
                await asyncio.wait_for(read_next_turn(), timeout=2)
            assert busy.value.status_code == 409
            await first.persist_turn("customer", cid, "question", "answer")
        assert await asyncio.wait_for(read_next_turn(), timeout=2) == ["question", "answer"]
    finally:
        await lock_engine.dispose()
        await engine.dispose()


async def test_account_history_is_scoped_to_verified_cms_customer() -> None:
    from fastapi import HTTPException

    url: str = os.getenv("TEST_POSTGRES_URL", "")
    if not url:
        pytest.skip("Requires a disposable TEST_POSTGRES_URL")
    sessions, engine = create_database(url)
    store = ConversationStore(session_factory=sessions)
    identifier: str = uuid4().hex
    scope: str = f"customer:{identifier}"
    try:
        await initialize_database(engine, url)
        await store.persist_turn(scope, identifier, "Вопрос", "Ответ")
        assert [item.conversation_id for item in await store.list_owned(scope, 10)] == [identifier]
        assert [item.content for item in await store.read_owned(identifier, scope)] == ["Вопрос", "Ответ"]
        assert not await store.list_owned("customer:other", 10)
        for other in ("customer", "customer:other", "admin"):
            with pytest.raises(HTTPException) as error:
                await store.read_owned(identifier, other)
            assert error.value.status_code == 404
            await store.hydrate(other, identifier)
            with pytest.raises(HTTPException):
                store.start_or_load(other, identifier, [])
        exported = await store.export_owned(identifier, scope)
        assert [item.content for item in exported.messages] == ["Вопрос", "Ответ"]
        async with sessions.begin() as session:
            session.add(ChatEventRecord(
                scope="customer", conversation_id=identifier, user_text="Вопрос", assistant_text="Ответ",
            ))
            session.add(OperatorTicketRecord(
                ticket_id=uuid4().hex, status="queued_local", reason="Вопрос",
                conversation_id=identifier, created_at=datetime.now(UTC),
            ))
        with pytest.raises(HTTPException):
            await store.delete_owned(identifier, "customer:other")
        await store.delete_owned(identifier, scope)
        assert await store.list_owned(scope, 10) == []
        with pytest.raises(HTTPException):
            await store.export_owned(identifier, scope)
        async with sessions() as session:
            assert await session.scalar(select(ChatEventRecord).where(
                ChatEventRecord.conversation_id == identifier
            )) is None
            assert await session.scalar(select(OperatorTicketRecord).where(
                OperatorTicketRecord.conversation_id == identifier
            )) is None
    finally:
        await engine.dispose()


async def test_retention_purges_expired_analytics() -> None:
    url = os.getenv("TEST_POSTGRES_URL", "")
    if not url:
        pytest.skip("Requires a disposable TEST_POSTGRES_URL")
    sessions, engine = create_database(url)
    store = ConversationStore(session_factory=sessions)
    expired, current = uuid4().hex, uuid4().hex
    try:
        await initialize_database(engine, url)
        async with sessions.begin() as session:
            for conversation_id, age in ((expired, 366), (current, 0)):
                session.add(ChatEventRecord(
                    scope="customer", conversation_id=conversation_id,
                    user_text="Вопрос", assistant_text="Ответ",
                    created_at=datetime.now(UTC) - timedelta(days=age),
                ))
        await store.prune_expired()
        async with sessions() as session:
            ids = (await session.scalars(select(ChatEventRecord.conversation_id).where(
                ChatEventRecord.conversation_id.in_([expired, current])
            ))).all()
        assert ids == [current]
    finally:
        await engine.dispose()


async def test_durable_turn_preserves_seed_history_after_reload() -> None:
    url: str = os.getenv("TEST_POSTGRES_URL", "")
    if not url:
        pytest.skip("Requires a disposable TEST_POSTGRES_URL")
    sessions, engine = create_database(url)
    store = ConversationStore(session_factory=sessions)
    try:
        await initialize_database(engine, url)
        cid, _ = store.start_or_load("customer", None, [
            {"role": "user", "content": "Начальный вопрос"},
            {"role": "assistant", "content": "Начальный ответ"},
        ])
        await store.persist_turn("customer", cid, "Следующий вопрос", "Следующий ответ")
        restored = ConversationStore(session_factory=sessions)
        await restored.hydrate("customer", cid)
        _, history = restored.start_or_load("customer", cid, [])
        assert [item["content"] for item in history] == [
            "Начальный вопрос", "Начальный ответ", "Следующий вопрос", "Следующий ответ",
        ]
    finally:
        await engine.dispose()
