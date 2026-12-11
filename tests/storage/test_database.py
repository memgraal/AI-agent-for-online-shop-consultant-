import os
from unittest.mock import create_autospec

import pytest
from sqlalchemy import Table, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncConnection, async_sessionmaker, create_async_engine
from sqlalchemy.schema import CreateTable

from app import config as config_module
from app.config import Settings
from app.constants import AI_AGENT_SETTINGS_ID
from app.enums import LLMProvider
from app.storage import database
from app.storage.database import (
    AssistantSettings,
    ChatEventRecord,
    ConversationMessageRecord,
    ConversationRecord,
    KnowledgeChunkRecord,
    KnowledgeDocumentRecord,
    OperatorTicketRecord,
)


class _Result:
    def __init__(self, value):
        self.value = value

    def scalar_one_or_none(self):
        return self.value


class _Session:
    def __init__(self, existing=None):
        self.existing = existing
        self.added = []
        self.commits = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def execute(self, _statement):
        return _Result(self.existing)

    def add(self, value):
        self.added.append(value)

    async def commit(self):
        self.commits += 1


def test_agent_settings_table_has_runtime_fields_and_json_prompts():
    table = AssistantSettings.__table__
    assert isinstance(table, Table)
    columns = table.c

    assert {
        "llm_provider",
        "llm_model",
        "llm_temperature",
        "llm_max_retries",
        "chat_context_max_messages",
        "system_prompts",
    }.issubset(columns.keys())
    assert columns.system_prompts.type.__class__.__name__ == "JSONB"

    ddl = str(
        CreateTable(table).compile(
            dialect=postgresql.dialect()
        )
    )
    assert "CREATE TABLE ai_agent_settings" in ddl
    assert "JSONB" in ddl


def test_runtime_persistence_tables_have_expected_primary_keys():
    for model, column in (
        (KnowledgeDocumentRecord, "document_id"),
        (KnowledgeChunkRecord, "id"),
        (OperatorTicketRecord, "ticket_id"),
        (ConversationRecord, "conversation_id"),
        (ConversationMessageRecord, "id"),
        (ChatEventRecord, "id"),
    ):
        table = model.__table__
        assert isinstance(table, Table)
        assert table.primary_key.columns.keys() == [column]


async def test_seed_agent_settings_creates_one_initial_row(monkeypatch):
    session = _Session()

    class _SessionFactory:
        def __init__(self, *_args, **_kwargs):
            pass

        async def __aenter__(self):
            return session

        async def __aexit__(self, *_args):
            return None

    monkeypatch.setattr(database, "AsyncSession", _SessionFactory)
    monkeypatch.setattr(
        config_module,
        "settings",
        Settings(
            llm_provider=LLMProvider.OPENAI_COMPATIBLE,
            llm_model="local-test-model",
            llm_base_url="http://127.0.0.1:11434/v1",
        ),
    )

    await database._seed_agent_settings(create_autospec(AsyncConnection, instance=True))

    assert session.commits == 1
    assert len(session.added) == 1
    row = session.added[0]
    assert row.llm_provider == "openai-compatible"
    assert row.llm_model == "local-test-model"
    assert {
        "customer",
        "admin",
        "faq_analysis",
        "product_seo",
        "attribute_normalization",
    } == set(row.system_prompts)
    assert row.system_prompts["customer"]
    assert not hasattr(row, "llm_api_key")


async def test_seed_agent_settings_does_not_overwrite_existing_row(monkeypatch):
    existing = AssistantSettings(
        id=1,
        system_prompts={
            "customer": "custom customer",
            "admin": "custom admin",
            "faq_analysis": "custom faq",
            "product_seo": "custom seo",
            "attribute_normalization": "custom normalization",
        },
    )
    session = _Session(existing=existing)

    class _SessionFactory:
        def __init__(self, *_args, **_kwargs):
            pass

        async def __aenter__(self):
            return session

        async def __aexit__(self, *_args):
            return None

    monkeypatch.setattr(database, "AsyncSession", _SessionFactory)

    await database._seed_agent_settings(create_autospec(AsyncConnection, instance=True))

    assert session.added == []
    assert session.commits == 0


async def test_initialize_database_seeds_with_single_connection() -> None:
    url: str = os.getenv("TEST_POSTGRES_URL", "")
    if not url:
        pytest.skip("Requires a disposable TEST_POSTGRES_URL")
    engine = create_async_engine(url, pool_size=1, max_overflow=0, pool_timeout=1)
    sessions = async_sessionmaker(engine)
    try:
        await database.initialize_database(engine, url)
        async with sessions() as session:
            row = await session.scalar(
                select(AssistantSettings).where(AssistantSettings.id == AI_AGENT_SETTINGS_ID)
            )
            assert row is not None
            assert row.system_prompts["customer"]
    finally:
        await engine.dispose()
