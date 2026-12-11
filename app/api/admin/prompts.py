import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.shared.documentation import endpoint_docs
from app.api.shared.contracts import ADMIN_PROMPTS_PATH
from app.api.shared.auth import require_admin
from app.schemas.content.prompts import (
    PromptProfileUpdate,
    PromptRole,
    PromptRoleSnapshot,
    PromptRoleUpdate,
    PromptSettingsSnapshot,
    PromptSettingsUpdate,
)
from app.services.logging import log_event
from app.services.runtime.configuration.prompts import (
    read_prompts,
    save_prompt_profile,
    save_prompts,
    save_role_prompt,
)
from app.shop_context import for_shop

router = APIRouter(
    prefix=ADMIN_PROMPTS_PATH,
    dependencies=[Depends(require_admin)],
    tags=["admin prompts"],
)
logger = logging.getLogger("app.api.admin_prompts")


def _sessions(request: Request) -> async_sessionmaker[AsyncSession] | None:
    return for_shop(
        getattr(request.app.state, "session_factory", None),
        lambda shop: shop.agent_sessions,
    )


def _write_sessions(request: Request) -> async_sessionmaker[AsyncSession]:
    sessions = _sessions(request)
    if sessions is None:
        raise HTTPException(
            status_code=503,
            detail="Для сохранения промптов подключите PostgreSQL агента.",
        )
    return sessions


def _with_shop(
    snapshot: PromptSettingsSnapshot, *, saved: bool = False
) -> PromptSettingsSnapshot:
    snapshot.shop_id = for_shop(None, lambda shop: shop.config.id)
    if saved:
        log_event(
            logger, logging.INFO, "admin.prompts_updated", revision=snapshot.revision
        )
    return snapshot


def _role_response(
    snapshot: PromptSettingsSnapshot, role: PromptRole
) -> PromptRoleSnapshot:
    return PromptRoleSnapshot(
        role=role,
        text=getattr(snapshot.prompts, role),
        revision=snapshot.revision,
        updated_at=snapshot.updated_at,
        shop_id=snapshot.shop_id,
    )


@router.get(
    "",
    response_model=PromptSettingsSnapshot,
    **endpoint_docs(
        "Получить профиль магазина и промпты",
        "Возвращает тексты пяти ролей, профиль и ревизию. Используйте ревизию для изменений.",
        protected=True,
    ),
)
async def get_prompts(request: Request) -> PromptSettingsSnapshot:
    return _with_shop(await read_prompts(_sessions(request)))


@router.put(
    "",
    response_model=PromptSettingsSnapshot,
    **endpoint_docs(
        "Заменить профиль и все промпты",
        "Принимает полный набор из пяти ролей и актуальную ревизию. `profile: null` очищает профиль магазина. Новая версия читается при следующем запросе.",
        protected=True,
        errors={
            409: "Ревизия устарела. Запросите актуальное состояние перед сохранением.",
            503: "Для изменения нужна рабочая PostgreSQL магазина.",
        },
        examples={
            "replace": {
                "revision": 1,
                "profile": {
                    "name": "Точка защиты",
                    "specialization": "Охранные системы",
                    "assortment": "Камеры и сигнализации",
                    "catalog_terms": ["видеорегистратор"],
                },
                "prompts": {
                    "customer": "Помогай покупателям выбрать оборудование по задаче.",
                    "admin": "Помогай администратору работать с каталогом.",
                    "faq_analysis": "Группируй вопросы и готовь черновики ответов "
                    "по контексту.",
                    "product_seo": "Создавай черновики описаний по подтверждённым "
                    "данным.",
                    "attribute_normalization": "Приводи характеристики к "
                    "единообразному формату.",
                },
            }
        },
    ),
)
async def update_prompts(
    request: Request, updates: PromptSettingsUpdate
) -> PromptSettingsSnapshot:
    return _with_shop(await save_prompts(_write_sessions(request), updates), saved=True)


@router.put(
    "/profile",
    response_model=PromptSettingsSnapshot,
    **endpoint_docs(
        "Обновить профиль магазина",
        "Заменяет название, специализацию, ассортимент, термины каталога и варианты классификации товаров. Тексты ролей сохраняются. `profile: null` очищает профиль.",
        protected=True,
        errors={
            409: "Ревизия устарела. Запросите актуальное состояние перед сохранением.",
            503: "Для изменения нужна рабочая PostgreSQL магазина.",
        },
        examples={
            "shop_profile": {
                "revision": 1,
                "profile": {
                    "name": "Точка защиты",
                    "specialization": "Охранные системы",
                    "assortment": "Камеры и сигнализации",
                    "catalog_terms": ["видеорегистратор"],
                    "product_classification": {
                        "categories": {"видеонаблюдение": "Камеры и запись видео", "другое": "Вне категорий"},
                        "product_types": {"камера": "Устройство видеозахвата", "другое": "Тип неясен"},
                        "purposes": {"уличное наблюдение": "Контроль территории", "другое": "Назначение неясно"},
                    },
                },
            }
        },
    ),
)
async def update_prompt_profile(
    request: Request, updates: PromptProfileUpdate
) -> PromptSettingsSnapshot:
    return _with_shop(
        await save_prompt_profile(_write_sessions(request), updates), saved=True
    )


@router.get(
    "/{role}",
    response_model=PromptRoleSnapshot,
    **endpoint_docs(
        "Получить промпт выбранной роли",
        "Возвращает текущий текст и ревизию. Роли: `customer`, `admin`, `faq_analysis`, `product_seo`, `attribute_normalization`.",
        protected=True,
    ),
)
async def get_role_prompt(request: Request, role: PromptRole) -> PromptRoleSnapshot:
    return _role_response(await get_prompts(request), role)


@router.patch(
    "/{role}",
    response_model=PromptRoleSnapshot,
    **endpoint_docs(
        "Изменить один промпт",
        "Передайте актуальную `revision` и новый `text`. Остальные роли и профиль сохраняются. "
        "Чтобы восстановить шаблон из кода, отправьте `null` в поле `text`.\n\n"
        '```json\n{"revision": 1, "text": null}\n```',
        protected=True,
        errors={
            409: "Ревизия устарела. Запросите актуальное состояние перед сохранением.",
            503: "Для изменения нужна рабочая PostgreSQL магазина.",
        },
        examples={
            "edit": {
                "revision": 1,
                "text": "Уточняй тип объекта перед подбором оборудования.",
            },
        },
    ),
)
async def update_role_prompt(
    request: Request,
    role: PromptRole,
    updates: PromptRoleUpdate,
) -> PromptRoleSnapshot:
    snapshot = await save_role_prompt(_write_sessions(request), role, updates)
    return _role_response(_with_shop(snapshot, saved=True), role)
