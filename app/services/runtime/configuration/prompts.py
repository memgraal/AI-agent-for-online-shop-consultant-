from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import UTC, datetime

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.constants import AI_AGENT_SETTINGS_ID
from app.schemas.content.prompts import (
    PromptProfileUpdate,
    PromptRole,
    PromptRoleUpdate,
    PromptSettingsSnapshot,
    PromptSettingsUpdate,
)
from app.services.runtime.configuration.agent_settings import (
    PROMPT_PROFILE_KEY,
    active_agent_settings,
    default_prompts,
    prompt_snapshot,
)
from app.storage.models import AssistantSettings

_turn_prompts: ContextVar[PromptSettingsSnapshot | None] = ContextVar(
    "turn_prompts", default=None
)


async def read_prompts(
    sessions: async_sessionmaker[AsyncSession] | None,
) -> PromptSettingsSnapshot:
    if sessions is None:
        current = active_agent_settings().get()
        return prompt_snapshot(
            current.settings.system_prompts, current.revision, current.updated_at
        )
    async with sessions() as session:
        record = (
            await session.execute(
                select(
                    AssistantSettings.system_prompts,
                    AssistantSettings.revision,
                    AssistantSettings.updated_at,
                ).where(AssistantSettings.id == AI_AGENT_SETTINGS_ID)
            )
        ).one()
    return prompt_snapshot(record.system_prompts, record.revision, record.updated_at)


async def save_prompts(
    sessions: async_sessionmaker[AsyncSession],
    updates: PromptSettingsUpdate,
) -> PromptSettingsSnapshot:
    return await _save_changes(
        sessions,
        updates.revision,
        {
            **updates.prompts.model_dump(),
            PROMPT_PROFILE_KEY: updates.profile.model_dump(mode="json")
            if updates.profile
            else None,
        },
    )


async def save_role_prompt(
    sessions: async_sessionmaker[AsyncSession],
    role: PromptRole,
    updates: PromptRoleUpdate,
) -> PromptSettingsSnapshot:
    text = (
        updates.text if updates.text is not None else getattr(default_prompts(), role)
    )
    return await _save_changes(sessions, updates.revision, {role: text})


async def save_prompt_profile(
    sessions: async_sessionmaker[AsyncSession],
    updates: PromptProfileUpdate,
) -> PromptSettingsSnapshot:
    return await _save_changes(
        sessions,
        updates.revision,
        {
            PROMPT_PROFILE_KEY: updates.profile.model_dump(mode="json")
            if updates.profile
            else None,
        },
    )


async def _save_changes(
    sessions: async_sessionmaker[AsyncSession],
    revision: int,
    changes: Mapping[str, object],
) -> PromptSettingsSnapshot:
    async with sessions() as session, session.begin():
        row = (
            await session.scalars(
                select(AssistantSettings)
                .where(AssistantSettings.id == AI_AGENT_SETTINGS_ID)
                .with_for_update()
            )
        ).one()
        if row.revision != revision:
            raise HTTPException(
                status_code=409,
                detail="Промпты уже изменились. Загрузите текущую версию перед сохранением.",
            )
        values = {**row.system_prompts, **changes}
        if values.get(PROMPT_PROFILE_KEY) is None:
            values.pop(PROMPT_PROFILE_KEY, None)
        row.system_prompts = values
        row.revision += 1
        row.updated_at = datetime.now(UTC)
        return prompt_snapshot(values, row.revision, row.updated_at)


@asynccontextmanager
async def prompt_turn() -> AsyncIterator[None]:
    if _turn_prompts.get() is not None:
        yield
        return
    token = _turn_prompts.set(
        await read_prompts(active_agent_settings().prompt_sessions)
    )
    try:
        yield
    finally:
        _turn_prompts.reset(token)


async def active_prompt_settings() -> PromptSettingsSnapshot:
    snapshot = _turn_prompts.get()
    if snapshot is None:
        return await read_prompts(active_agent_settings().prompt_sessions)
    return snapshot


async def resolve_prompt(role: PromptRole) -> str:
    snapshot = await active_prompt_settings()
    prompt = str(getattr(snapshot.prompts, role))
    profile = snapshot.profile
    if profile is None:
        return prompt
    terms: str = (
        "\nТермины каталога: " + ", ".join(profile.catalog_terms)
        if role == "customer" and profile.catalog_terms
        else ""
    )
    return (
        f"{prompt}\n\n"
        "Профиль текущего магазина. Используй его название, специализацию и ассортимент "
        "вместо отраслевых примеров из шаблона. Наличие и характеристики проверяй по источникам.\n"
        f"Магазин: {profile.name}\n"
        f"Специализация: {profile.specialization}\n"
        f"Ассортимент: {profile.assortment or 'уточняй по каталогу'}"
        f"{terms}"
    )
