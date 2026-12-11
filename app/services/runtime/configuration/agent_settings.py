"""Runtime cache and PostgreSQL persistence for editable AI-agent settings."""

from collections.abc import Mapping
from datetime import UTC, datetime
from threading import RLock

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings as environment_settings
from app.constants import AI_AGENT_SETTINGS_ID
from app.enums import LLMProvider
from app.prompts.admin import ADMIN_SYSTEM_PROMPT
from app.prompts.admin_catalog import ATTRIBUTE_NORMALIZATION_SYSTEM_PROMPT
from app.prompts.admin_product import PRODUCT_SEO_SYSTEM_PROMPT
from app.prompts.customer import CUSTOMER_SYSTEM_PROMPT
from app.prompts.faq_analysis import FAQ_ANALYSIS_SYSTEM_PROMPT
from app.schemas.admin.agent_settings import AgentSettingsInput, AgentSettingsSnapshot
from app.schemas.content.prompts import PromptFields, PromptSettingsSnapshot, ShopPromptProfile
from app.shop_context import for_shop
from app.storage.database import AssistantSettings


PROMPT_PROFILE_KEY = "_shop_profile"
SETTINGS_CONFLICT_DETAIL = (
    "Настройки или промпты уже изменились. Загрузите текущую версию перед сохранением."
)


class AgentSettingsStore:
    """Keep settings fast to read while persisting updates transactionally."""

    def __init__(self, *, fixed_transport: tuple[LLMProvider, str | None] | None = None) -> None:
        self._lock = RLock()
        self._revision = 1
        self._updated_at = datetime.now(UTC)
        self._settings = _settings_from_environment()
        self._database_loaded = False
        self._local_override = False
        self._fixed_transport = fixed_transport
        self.prompt_sessions: async_sessionmaker[AsyncSession] | None = None

    async def initialize(
        self, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        """Load the singleton row after the database schema is ready."""
        async with session_factory() as session:
            row = (
                await session.execute(
                    select(AssistantSettings).where(
                        AssistantSettings.id == AI_AGENT_SETTINGS_ID
                    )
                )
            ).scalar_one_or_none()
        if row is None:
            return
        self._replace_from_row(row)
        self.prompt_sessions = session_factory

    def get(self) -> AgentSettingsSnapshot:
        with self._lock:
            # Tests and local deployments may change env-backed settings before
            # PostgreSQL is configured. Keep that fallback live until either a
            # database row or an explicit in-memory update takes ownership.
            if not self._database_loaded and not self._local_override:
                self._settings = _settings_from_environment()
            return self._snapshot()

    async def latest(self) -> AgentSettingsSnapshot:
        if self.prompt_sessions is None:
            return self.get()
        async with self.prompt_sessions() as session:
            row = (await session.scalars(
                select(AssistantSettings).where(AssistantSettings.id == AI_AGENT_SETTINGS_ID)
            )).one()
        return AgentSettingsSnapshot(
            revision=row.revision,
            updated_at=row.updated_at or datetime.now(UTC),
            settings=self._settings_from_row(row),
        )

    async def refresh(self) -> bool:
        if self.prompt_sessions is None:
            return False
        snapshot = await self.latest()
        with self._lock:
            if snapshot.revision <= self._revision:
                return False
            model_changed = (
                self._settings.model_dump(exclude={"system_prompts"})
                != snapshot.settings.model_dump(exclude={"system_prompts"})
            )
            self._settings = snapshot.settings
            self._revision = snapshot.revision
            self._updated_at = snapshot.updated_at
            return model_changed

    def prompt(self, role: str) -> str:
        """Return a prompt by role for agents that build messages per request."""
        with self._lock:
            return self._settings.system_prompts.get(role, "")

    async def update_persistent(
        self,
        new_settings: AgentSettingsInput,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        expected_revision: int,
    ) -> AgentSettingsSnapshot:
        """Update the singleton row under a database lock and refresh the cache."""
        async with session_factory() as session:
            row = (
                await session.execute(
                    select(AssistantSettings)
                    .where(AssistantSettings.id == AI_AGENT_SETTINGS_ID)
                    .with_for_update()
                )
            ).scalar_one()
            if row.revision != expected_revision:
                raise HTTPException(status_code=409, detail=SETTINGS_CONFLICT_DETAIL)
            row.revision += 1
            row.updated_at = datetime.now(UTC)
            _copy_to_row(row, new_settings)
            await session.commit()
            revision = row.revision
            updated_at = row.updated_at or datetime.now(UTC)
        with self._lock:
            self._revision = revision
            self._updated_at = updated_at
            self._settings = new_settings.model_copy(deep=True)
            self._database_loaded = True
            self._local_override = False
            return self._snapshot()

    def update(
        self, new_settings: AgentSettingsInput, *, expected_revision: int
    ) -> AgentSettingsSnapshot:
        """Update the process-local cache when PostgreSQL is not configured."""
        with self._lock:
            if self._revision != expected_revision:
                raise HTTPException(status_code=409, detail=SETTINGS_CONFLICT_DETAIL)
            self._revision += 1
            self._updated_at = datetime.now(UTC)
            self._settings = new_settings.model_copy(deep=True)
            self._local_override = True
            return self._snapshot()

    async def save(
        self,
        new_settings: AgentSettingsInput,
        session_factory: async_sessionmaker[AsyncSession] | None,
        *,
        expected_revision: int,
    ) -> AgentSettingsSnapshot:
        transport = self._fixed_transport or (
            environment_settings.llm_provider, environment_settings.llm_base_url
        )
        if (new_settings.llm_provider, new_settings.llm_base_url) != transport:
            raise HTTPException(
                status_code=422,
                detail="Провайдер и адрес модели задаются для сервиса при запуске.",
            )
        if session_factory is None:
            return self.update(new_settings, expected_revision=expected_revision)
        return await self.update_persistent(
            new_settings, session_factory, expected_revision=expected_revision
        )

    def _settings_from_row(self, row: AssistantSettings) -> AgentSettingsInput:
        provider, base_url = self._fixed_transport or (
            environment_settings.llm_provider, environment_settings.llm_base_url
        )
        return AgentSettingsInput(
            llm_provider=provider,
            llm_model=row.llm_model,
            llm_base_url=base_url,
            llm_timeout_seconds=row.llm_timeout_seconds,
            llm_temperature=row.llm_temperature,
            llm_max_retries=row.llm_max_retries,
            llm_quick_max_output_tokens=row.llm_quick_max_output_tokens,
            llm_max_output_tokens=row.llm_max_output_tokens,
            chat_context_max_messages=row.chat_context_max_messages,
            chat_max_context_tokens=row.chat_max_context_tokens,
            agent_recursion_limit=row.agent_recursion_limit,
            agent_max_llm_calls=row.agent_max_llm_calls,
            system_prompts={key: value for key, value in row.system_prompts.items() if isinstance(value, str)},
        )

    def _replace_from_row(self, row: AssistantSettings) -> None:
        loaded = self._settings_from_row(row)
        with self._lock:
            self._revision = row.revision
            self._updated_at = row.updated_at or datetime.now(UTC)
            self._settings = loaded
            self._database_loaded = True
            self._local_override = False

    def _snapshot(self) -> AgentSettingsSnapshot:
        return AgentSettingsSnapshot(
            revision=self._revision,
            updated_at=self._updated_at,
            settings=self._settings.model_copy(deep=True),
        )


def _settings_from_environment() -> AgentSettingsInput:
    return AgentSettingsInput(
        llm_provider=environment_settings.llm_provider,
        llm_model=environment_settings.llm_model,
        llm_base_url=environment_settings.llm_base_url,
        llm_timeout_seconds=environment_settings.llm_timeout_seconds,
        llm_temperature=environment_settings.llm_temperature,
        llm_max_retries=environment_settings.llm_max_retries,
        llm_quick_max_output_tokens=environment_settings.llm_quick_max_output_tokens,
        llm_max_output_tokens=environment_settings.llm_max_output_tokens,
        chat_context_max_messages=environment_settings.chat_context_max_messages,
        chat_max_context_tokens=environment_settings.chat_max_context_tokens,
        agent_recursion_limit=environment_settings.agent_recursion_limit,
        agent_max_llm_calls=environment_settings.agent_max_llm_calls,
        system_prompts=default_prompts().model_dump(),
    )


def default_prompts() -> PromptFields:
    return PromptFields(
        customer=CUSTOMER_SYSTEM_PROMPT,
        admin=ADMIN_SYSTEM_PROMPT,
        faq_analysis=FAQ_ANALYSIS_SYSTEM_PROMPT,
        product_seo=PRODUCT_SEO_SYSTEM_PROMPT,
        attribute_normalization=ATTRIBUTE_NORMALIZATION_SYSTEM_PROMPT,
    )


def prompt_snapshot(
    values: Mapping[str, object], revision: int, updated_at: datetime,
) -> PromptSettingsSnapshot:
    profile = values.get(PROMPT_PROFILE_KEY)
    defaults = default_prompts().model_dump()
    return PromptSettingsSnapshot(
        profile=ShopPromptProfile.model_validate(profile) if isinstance(profile, dict) else None,
        prompts=PromptFields.model_validate({
            role: values.get(role, default) for role, default in defaults.items()
        }),
        revision=revision,
        updated_at=updated_at,
    )


def _copy_to_row(row: AssistantSettings, value: AgentSettingsInput) -> None:
    for field in (
        "llm_provider",
        "llm_model",
        "llm_base_url",
        "llm_timeout_seconds",
        "llm_temperature",
        "llm_max_retries",
        "llm_quick_max_output_tokens",
        "llm_max_output_tokens",
        "chat_context_max_messages",
        "chat_max_context_tokens",
        "agent_recursion_limit",
        "agent_max_llm_calls",
    ):
        setattr(row, field, getattr(value, field))
    profile = row.system_prompts.get(PROMPT_PROFILE_KEY)
    prompts: dict[str, object] = {**value.system_prompts}
    if isinstance(profile, dict):
        prompts[PROMPT_PROFILE_KEY] = profile
    row.system_prompts = prompts


agent_settings = AgentSettingsStore()


def active_agent_settings() -> AgentSettingsStore:
    return for_shop(agent_settings, lambda shop: shop.agent_settings)


async def refresh_agent_settings() -> None:
    if await active_agent_settings().refresh():
        from app.api.admin.assistant import _clear_agent_caches

        _clear_agent_caches()
