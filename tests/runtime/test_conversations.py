import asyncio
import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast

import pytest
from fastapi import HTTPException
from langchain_core.messages import AIMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.schemas.conversation.chat import ChatRequest
from app.services.conversation.chat import ChatService
from app.services.conversation.conversations import ConversationStore
from app.storage.database import ConversationRecord


def test_store_bounds_retained_history_by_utf8_bytes() -> None:
    from app.services.conversation.conversations import MAX_CACHED_HISTORY_BYTES

    store = ConversationStore(max_sessions=1)
    seed = [{"role": "user", "content": "🙂" * 10_000} for _ in range(10)]
    _, history = store.start_or_load("customer", None, seed)
    assert 0 < sum(len(item["content"].encode("utf-8")) for item in history) <= MAX_CACHED_HISTORY_BYTES


async def test_failed_new_turn_releases_session_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services.conversation import chat as chat_service

    class Unavailable:
        async def ainvoke(self, payload: object, *, config: object) -> object:
            raise RuntimeError("model unavailable")

    store = ConversationStore(max_sessions=1)
    monkeypatch.setattr(chat_service, "conversation_store", store)
    service = ChatService(
        scope="customer", agent_factory=Unavailable, logger=logging.getLogger(__name__),
        failure_message="test failure",
    )
    for _ in range(2):
        with pytest.raises(RuntimeError, match="model unavailable"):
            await service.reply(ChatRequest(message="Подберите модель"))


def test_conversation_store_keeps_scope_isolated_and_updates_existing_turns():
    store = ConversationStore(max_sessions=2)
    customer_id, _ = store.start_or_load("customer", None, [])
    store.append_turn("customer", customer_id, "Вопрос", "Ответ")

    with pytest.raises(HTTPException) as error:
        store.start_or_load("admin", customer_id, [])

    assert error.value.status_code == 404
    same_id, messages = store.start_or_load("customer", customer_id, [])
    assert same_id == customer_id
    assert messages == [
        {"role": "user", "content": "Вопрос"},
        {"role": "assistant", "content": "Ответ"},
    ]


def test_conversation_store_rejects_new_sessions_when_capacity_is_reached():
    store = ConversationStore(max_sessions=1)
    store.start_or_load("customer", None, [])

    with pytest.raises(HTTPException) as error:
        store.start_or_load("customer", None, [])

    assert error.value.status_code == 503
    assert error.value.headers == {"Retry-After": "5"}


def test_conversation_store_expires_oldest_sessions_before_enforcing_capacity():
    store = ConversationStore(max_sessions=1)
    old_id, _ = store.start_or_load("customer", None, [])
    store._sessions[("customer", old_id)].touched_at -= 60 * 60 * 25

    new_id, _ = store.start_or_load("customer", None, [])

    assert new_id != old_id
    assert len(store._sessions) == 1


async def test_parallel_turns_for_one_conversation_use_the_latest_completed_history(monkeypatch):
    import app.services.conversation.chat as chat_module

    store = ConversationStore(max_sessions=4)
    conversation_id, _ = store.start_or_load("customer", None, [])
    monkeypatch.setattr(chat_module, "conversation_store", store)

    class Graph:
        received = []

        async def ainvoke(self, input_value, config):
            self.received.append(input_value["messages"])
            await asyncio.sleep(0.01)
            return {"messages": [AIMessage(content="ответ") ]}

    graph = Graph()
    service = ChatService(
        scope="customer",
        agent_factory=lambda: graph,
        logger=logging.getLogger("test.conversations"),
        failure_message="ошибка",
    )

    await asyncio.gather(
        service.reply(ChatRequest(message="первый", conversation_id=conversation_id)),
        service.reply(ChatRequest(message="второй", conversation_id=conversation_id)),
    )

    assert len(graph.received) == 2
    assert "первый" in [message.content for message in graph.received[1]]


async def test_conversation_store_hydrates_persistent_context_for_matching_scope():
    record = ConversationRecord(
        conversation_id="persistent-1",
        scope="customer",
        summary="Клиент выбирает камеру.",
        touched_at=datetime.now(UTC),
    )

    class _Result:
        def __iter__(self):
            return iter([
                SimpleNamespace(role="assistant", content="Уточните площадь"),
                SimpleNamespace(role="user", content="Нужна камера"),
            ])

    class _Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, _model, _conversation_id):
            return record

        async def execute(self, _statement):
            return _Result()

    class _SessionFactory:
        def __call__(self):
            return _Session()

    store = ConversationStore(
        session_factory=cast(async_sessionmaker[AsyncSession], _SessionFactory()),
    )
    await store.hydrate("customer", "persistent-1")

    conversation_id, messages = store.start_or_load("customer", "persistent-1", [])

    assert conversation_id == "persistent-1"
    assert messages == [
        {"role": "user", "content": "Нужна камера"},
        {"role": "assistant", "content": "Уточните площадь"},
    ]
    assert store.get_summary("customer", conversation_id) == "Клиент выбирает камеру."


async def test_conversation_store_does_not_hydrate_other_scope():
    class _Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, _model, _conversation_id):
            return ConversationRecord(
                conversation_id="persistent-2",
                scope="admin",
                touched_at=datetime.now(UTC),
            )

    class _SessionFactory:
        def __call__(self):
            return _Session()

    store = ConversationStore(
        session_factory=cast(async_sessionmaker[AsyncSession], _SessionFactory()),
    )
    await store.hydrate("customer", "persistent-2")

    with pytest.raises(HTTPException) as error:
        store.start_or_load("customer", "persistent-2", [])

    assert error.value.status_code == 404
