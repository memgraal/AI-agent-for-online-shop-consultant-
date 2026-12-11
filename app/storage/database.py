"""Async database lifecycle and settings bootstrap for assistant runtime state."""

import asyncio

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app import config
from app.constants import AI_AGENT_SETTINGS_ID
from app.storage.models import (
    AssistantContentHistory,
    AssistantContentState,
    AssistantSettings,
    Base,
    ChatEventRecord,
    ConversationMessageRecord,
    ConversationRecord,
    KnowledgeChunkRecord,
    KnowledgeDocumentRecord,
    KnowledgeDocumentVersionRecord,
    OperatorTicketRecord,
)

__all__ = [
    "AssistantContentHistory",
    "AssistantContentState",
    "AssistantSettings",
    "Base",
    "ChatEventRecord",
    "ConversationMessageRecord",
    "ConversationRecord",
    "KnowledgeChunkRecord",
    "KnowledgeDocumentRecord",
    "KnowledgeDocumentVersionRecord",
    "OperatorTicketRecord",
    "close_database",
    "create_database",
    "initialize_database",
]


def create_database(
    url: str, *, read_only: bool = False,
) -> tuple[async_sessionmaker[AsyncSession], AsyncEngine]:
    connect_args = {"server_settings": {"default_transaction_read_only": "on"}} if read_only else {}
    engine = create_async_engine(
        url, pool_pre_ping=True, pool_size=config.settings.database_pool_size,
        max_overflow=config.settings.database_max_overflow, connect_args=connect_args,
    )
    return async_sessionmaker(engine, expire_on_commit=False), engine


def create_database_probe(url: str) -> AsyncEngine:
    return create_async_engine(url, pool_pre_ping=True, pool_size=1, max_overflow=0)


async def initialize_database(engine: AsyncEngine, database_url: str) -> None:
    from app.storage.migrations import upgrade_database

    async with engine.connect() as connection:
        await connection.execution_options(isolation_level="AUTOCOMMIT")
        try:
            # A waiting transaction can block CREATE INDEX CONCURRENTLY on PostgreSQL 16.
            while not await connection.scalar(text("SELECT pg_try_advisory_lock(731942, 0)")):
                await asyncio.sleep(0.2)
            await upgrade_database(database_url)
            await connection.rollback()
            await connection.execution_options(
                isolation_level=connection.default_isolation_level
            )
            await _seed_agent_settings(connection)
        finally:
            # Closing the physical session releases its lock before returning the pool slot.
            await connection.invalidate()


async def _seed_agent_settings(connection: AsyncConnection) -> None:
    """Create the initial agent settings row without persisting any secret."""
    from app.prompts.admin import ADMIN_SYSTEM_PROMPT
    from app.prompts.admin_catalog import ATTRIBUTE_NORMALIZATION_SYSTEM_PROMPT
    from app.prompts.admin_product import PRODUCT_SEO_SYSTEM_PROMPT
    from app.prompts.customer import CUSTOMER_SYSTEM_PROMPT
    from app.prompts.faq_analysis import FAQ_ANALYSIS_SYSTEM_PROMPT

    settings = config.settings
    default_prompts = _default_system_prompts(
        customer=CUSTOMER_SYSTEM_PROMPT,
        admin=ADMIN_SYSTEM_PROMPT,
        faq_analysis=FAQ_ANALYSIS_SYSTEM_PROMPT,
        product_seo=PRODUCT_SEO_SYSTEM_PROMPT,
        attribute_normalization=ATTRIBUTE_NORMALIZATION_SYSTEM_PROMPT,
    )
    async with AsyncSession(connection, expire_on_commit=False) as session:
        existing = (
            await session.execute(
                select(AssistantSettings)
                .where(AssistantSettings.id == AI_AGENT_SETTINGS_ID)
                .with_for_update()
            )
        ).scalar_one_or_none()
        if existing is not None:
            existing_prompts = existing.system_prompts or {}
            missing_prompts = {
                key: value
                for key, value in default_prompts.items()
                if key not in existing_prompts
            }
            if missing_prompts:
                existing.system_prompts = {**existing_prompts, **missing_prompts}
                await session.commit()
            return

        session.add(
            AssistantSettings(
                id=AI_AGENT_SETTINGS_ID,
                revision=1,
                llm_provider=settings.llm_provider.value,
                llm_model=settings.llm_model,
                llm_base_url=settings.llm_base_url,
                llm_timeout_seconds=settings.llm_timeout_seconds,
                llm_temperature=settings.llm_temperature,
                llm_max_retries=settings.llm_max_retries,
                llm_quick_max_output_tokens=settings.llm_quick_max_output_tokens,
                llm_max_output_tokens=settings.llm_max_output_tokens,
                chat_context_max_messages=settings.chat_context_max_messages,
                chat_max_context_tokens=settings.chat_max_context_tokens,
                agent_recursion_limit=settings.agent_recursion_limit,
                agent_max_llm_calls=settings.agent_max_llm_calls,
                system_prompts=default_prompts,
            )
        )
        await session.commit()


def _default_system_prompts(
    *,
    customer: str,
    admin: str,
    faq_analysis: str,
    product_seo: str,
    attribute_normalization: str,
) -> dict[str, str]:
    """Return the initial role-to-prompt mapping stored in PostgreSQL.

    The keys are application role identifiers, not model names. Keeping this
    mapping in JSONB lets a future admin API add or edit a prompt without
    changing the table schema for every new agent role.
    """
    return {
        "customer": customer,
        "admin": admin,
        "faq_analysis": faq_analysis,
        "product_seo": product_seo,
        "attribute_normalization": attribute_normalization,
    }


async def close_database(engine: AsyncEngine | None) -> None:
    if engine is not None:
        await engine.dispose()
