from functools import lru_cache
import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from langgraph.graph.state import CompiledStateGraph

from app.api.shared.documentation import endpoint_docs
from app.api.shared.contracts import ADMIN_ASSISTANT_PREFIX
from app.shop_context import current_shop, for_shop
from app.agents.admin import build_admin_agent
from app.api.shared.auth import require_admin
from app.api.chat.handlers import invoke_chat
from app.schemas.conversation.chat import ChatRequest, ChatResponse
from app.schemas.content.content_controls import ContentControlsInput, ContentControlsSnapshot
from app.schemas.admin.admin_analytics import QuestionAnalyticsResponse
from app.schemas.admin.agent_settings import (
    AgentSettingsInput,
    AgentSettingsSnapshot,
    AgentSettingsUpdate,
)
from app.schemas.conversation.operator import OperatorTicket
from app.services.runtime.configuration.content_controls import content_controls
from app.services.runtime.configuration.agent_settings import agent_settings
from app.services.conversation.chat import ChatService
from app.services.logging import log_event
from app.schemas.conversation.chat import StoredMessage
from app.services.conversation.operator_handoff import operator_handoff_queue, read_ticket_history
from app.repositories.analytics import analytics_repository

router = APIRouter(
    prefix=ADMIN_ASSISTANT_PREFIX,
    tags=["admin assistant"],
    dependencies=[Depends(require_admin)],
)
logger = logging.getLogger("app.api.admin_chat")


@router.get(
    "/operator-requests",
    response_model=list[OperatorTicket],
    **endpoint_docs(
        "Получить очередь обращений для админки",
        "Возвращает заявки магазина, которые ещё ожидают принятия. Лимит от 1 до 500, по умолчанию 100.",
        protected=True,
    ),
)
async def list_operator_requests(
    limit: int = Query(default=100, ge=1, le=500),
) -> list[OperatorTicket]:
    return await for_shop(operator_handoff_queue, lambda shop: shop.operator_queue).list_pending(limit=limit)


@router.get(
    "/operator-requests/{ticket_id}/history",
    response_model=list[StoredMessage],
    **endpoint_docs(
        "Получить контекст заявки для админки",
        "Возвращает реплики активного диалога, привязанного к заявке этого магазина.",
        protected=True,
        errors={404: "Заявка или доступный диалог не найдены."},
    ),
)
async def read_operator_history(ticket_id: str) -> list[StoredMessage]:
    return await read_ticket_history(ticket_id)


@router.get(
    "/analytics/questions",
    response_model=QuestionAnalyticsResponse,
    **endpoint_docs(
        "Получить частые вопросы покупателей",
        "Возвращает до 20 частых формулировок с частотой и датой последнего появления. `period` задаётся в днях, например `30d`. `question_count` — число формулировок в ответе.",
        protected=True,
        errors={503: "Хранилище аналитики не подключено или недоступно."},
    ),
)
async def get_question_analytics(
    period: str = Query(default="30d", min_length=1, max_length=20),
) -> QuestionAnalyticsResponse:
    result = await for_shop(analytics_repository, lambda shop: shop.analytics).summarize_questions(period)
    if not result.configured or not isinstance(result.data, dict):
        raise HTTPException(
            status_code=503,
            detail="Хранилище аналитики не подключено.",
        )
    return QuestionAnalyticsResponse.model_validate(result.data)


@router.get(
    "/content",
    response_model=ContentControlsSnapshot,
    **endpoint_docs(
        "Получить правила ответов магазина",
        "Возвращает текущий тон, список отключённых тем, сообщение для них, проверенные FAQ и ревизию.",
        protected=True,
    ),
)
async def get_content_controls() -> ContentControlsSnapshot:
    store = for_shop(content_controls, lambda shop: shop.content_controls)
    await store.refresh()
    return store.get()


@router.get(
    "/settings",
    response_model=AgentSettingsSnapshot,
    **endpoint_docs(
        "Получить настройки агента",
        "Возвращает параметры модели, лимиты, тексты по ролям и ревизию. Секреты провайдера задаются в окружении.",
        protected=True,
    ),
)
async def get_agent_settings() -> AgentSettingsSnapshot:
    """Return editable non-secret AI-agent settings and system prompts."""
    return await for_shop(agent_settings, lambda shop: shop.agent_settings).latest()


@router.put(
    "/settings",
    response_model=AgentSettingsSnapshot,
    **endpoint_docs(
        "Сохранить настройки агента",
        "Заменяет настройки. Передайте поля объекта `settings` и актуальную `revision` "
        "из ответа GET на одном уровне. "
        "Пропущенные необязательные поля получают значения по умолчанию. "
        "Сохраните текущие провайдер и адрес модели из конфигурации запуска, иначе API вернёт 422. "
        "Для правки одной роли используйте PATCH в разделе промптов.",
        protected=True,
        errors={
            409: "Настройки или промпты уже изменились. Загрузите текущую версию перед сохранением."
        },
        examples={
            "settings": {
                "revision": 1,
                "llm_provider": "openai",
                "llm_model": "gpt-4o-mini",
                "system_prompts": {
                    "customer": "Помогай покупателям выбрать оборудование.",
                    "admin": "Помогай администратору работать с каталогом.",
                    "faq_analysis": "Группируй вопросы и готовь черновики ответов по контексту.",
                },
            },
        },
    ),
)
async def update_agent_settings(
    update: AgentSettingsUpdate,
    request: Request,
) -> AgentSettingsSnapshot:
    """Persist AI-agent settings; credentials remain outside this API."""
    store = for_shop(agent_settings, lambda shop: shop.agent_settings)
    session_factory = for_shop(
        getattr(request.app.state, "session_factory", None), lambda shop: shop.agent_sessions,
    )
    new_settings = AgentSettingsInput.model_validate(
        update.model_dump(exclude={"revision"})
    )
    snapshot = await store.save(
        new_settings, session_factory, expected_revision=update.revision
    )
    _clear_agent_caches()
    log_event(
        logger,
        logging.INFO,
        "admin.agent_settings_updated",
        revision=snapshot.revision,
    )
    return snapshot


def _clear_agent_caches() -> None:
    """Rebuild model graphs after an admin changes model-level settings."""
    shop = current_shop.get()
    if shop is not None:
        shop.clear_agent_caches()
        return
    for factory in (_agent, _service):
        clear_cache = getattr(factory, "cache_clear", None)
        if clear_cache is not None:
            clear_cache()
    from app.api.chat import routes as customer_api
    from app.services.knowledge import faq_analysis

    for factory in (customer_api._agent, customer_api._service, faq_analysis._analyzer):
        clear_cache = getattr(factory, "cache_clear", None)
        if clear_cache is not None:
            clear_cache()


@router.put(
    "/content",
    response_model=ContentControlsSnapshot,
    **endpoint_docs(
        "Сохранить правила ответов магазина",
        "Заменяет набор настроек целиком и возвращает новую ревизию. Передавайте все списки, которые нужно сохранить.",
        protected=True,
        examples={
            "controls": {
                "tone": "friendly",
                "disabled_topics": [],
                "faqs": [
                    {
                        "question": "Где смотреть инструкцию?",
                        "answer": "Инструкция находится в карточке товара.",
                    }
                ],
            }
        },
    ),
)
async def update_content_controls(
    controls: ContentControlsInput,
    request: Request,
) -> ContentControlsSnapshot:
    store = for_shop(content_controls, lambda shop: shop.content_controls)
    session_factory = for_shop(
        getattr(request.app.state, "session_factory", None), lambda shop: shop.agent_sessions,
    )
    snapshot = await store.save(controls, session_factory)
    log_event(
        logger,
        logging.INFO,
        "admin.content_controls_updated",
        revision=snapshot.revision,
    )
    return snapshot


@router.get(
    "/content/history",
    response_model=list[ContentControlsSnapshot],
    **endpoint_docs(
        "Получить историю правил ответов",
        "Возвращает до 50 версий настроек контента с датами и ревизиями.",
        protected=True,
    ),
)
async def get_content_control_history() -> list[ContentControlsSnapshot]:
    store = for_shop(content_controls, lambda shop: shop.content_controls)
    await store.refresh()
    return store.history()


@lru_cache(maxsize=1)
def _agent() -> CompiledStateGraph:
    return build_admin_agent()


@lru_cache(maxsize=1)
def _service() -> ChatService:
    return ChatService(
        scope="admin",
        agent_factory=lambda: for_shop(_agent, lambda shop: shop.admin_agent)(),
        logger=logger,
        failure_message="Не удалось выполнить запрос администратора.",
    )


@router.post(
    "/chat",
    response_model=ChatResponse,
    **endpoint_docs(
        "Запросить помощь у административного агента",
        "Ассистент готовит черновики для каталога и пояснения к данным. `conversation_id` продолжает административный диалог.",
        protected=True,
        errors={
            404: "Диалог не найден, истёк или принадлежит другому аккаунту.",
            413: "Сообщение превышает бюджет контекста.",
            502: "Агент или провайдер не смог сформировать ответ.",
        },
        examples={"draft": {"message": "Подготовь SEO-черновик для уличной камеры."}},
    ),
)
async def admin_chat(request: ChatRequest) -> ChatResponse:
    return await invoke_chat(_service(), request)
