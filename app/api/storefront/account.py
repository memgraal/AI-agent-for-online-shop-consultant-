"""Server-to-server chat API for authenticated storefront accounts."""

from hashlib import sha256
import hmac
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import StreamingResponse

from app.api.shared.documentation import endpoint_docs
from app.api.shared.contracts import CUSTOMER_ID_HEADER, STOREFRONT_CHAT_PREFIX, STOREFRONT_KEY_HEADER
from app.shop_context import current_shop, for_shop
from app.api.chat.routes import _service
from app.api.chat.handlers import invoke_chat, stream_chat
from app.config import settings
from app.schemas.conversation.chat import ChatRequest, ChatResponse, ConversationExport, StoredConversation, StoredMessage
from app.schemas.commerce.orders import StorefrontQuote, StorefrontQuoteInput
from app.services.commerce.storefront_quote import (
    StorefrontCartNotFound, StorefrontQuoteUnavailable, fetch_storefront_quote,
)
from app.schemas.conversation.operator import OperatorRequest, OperatorTicket
from app.services.conversation.operator_handoff import HandoffQueueFull, operator_handoff_queue
from app.services.conversation.chat import ChatService
from app.services.conversation.conversations import conversation_store


router = APIRouter(prefix=STOREFRONT_CHAT_PREFIX, tags=["storefront account chat"])

CustomerID = Annotated[
    str, Header(alias=CUSTOMER_ID_HEADER, max_length=128, description="ID авторизованного покупателя в CMS.")
]


def account_scope(
    key: Annotated[str, Header(alias=STOREFRONT_KEY_HEADER, description="Серверный ключ CMS магазина.")] = "",
    account_id: CustomerID = "",
) -> str:
    shop = current_shop.get()
    secret = settings.storefront_api_key
    if shop is not None:
        shop_key = shop.config.storefront_api_key
        secret = shop_key.get_secret_value() if shop_key is not None else ""
    if len(secret) < 32 or not for_shop(conversation_store, lambda shop: shop.conversations).durable:
        raise HTTPException(status_code=503, detail="Сервис личного кабинета не настроен.")
    if not account_id.strip() or not hmac.compare_digest(key.encode(), secret.encode()):
        raise HTTPException(status_code=401, detail="Требуется авторизация CMS.")
    return "customer:" + sha256(account_id.encode()).hexdigest()


AccountScope = Annotated[str, Depends(account_scope)]


def account_service(scope: str) -> ChatService:
    service: ChatService = _service()
    return ChatService(
        scope=scope, agent_factory=service.agent_factory,
        logger=service.logger, failure_message=service.failure_message,
    )


@router.post(
    "",
    response_model=ChatResponse,
    **endpoint_docs(
        "Ответить покупателю в личном кабинете",
        "CMS передаёт ключ магазина и ID авторизованного покупателя. Ответ и ID диалога можно использовать для продолжения чата из этого аккаунта.",
        protected=True,
        errors={
            404: "Диалог не найден, истёк или принадлежит другому аккаунту.",
            413: "Сообщение превышает бюджет контекста.",
            502: "Агент или провайдер не смог сформировать ответ.",
        },
        examples={
            "question": {
                "message": "Сравни две камеры по питанию и подключению.",
                "detail": "detailed",
            }
        },
    ),
)
async def customer_reply(request: ChatRequest, scope: AccountScope) -> ChatResponse:
    return await invoke_chat(account_service(scope), request)


@router.post(
    "/stream",
    response_class=StreamingResponse,
    **endpoint_docs(
        "Ответить покупателю через SSE",
        "Поток привязан к аккаунту в CMS. Читает данные как `text/event-stream`. Возможны `progress`, `token` с полным текстом и `done` с ID диалога. Сбой после открытия потока приходит как событие `error`.",
        protected=True,
        streaming=True,
        errors={
            404: "Диалог не найден, истёк или принадлежит другому аккаунту.",
            413: "Сообщение превышает бюджет контекста.",
            502: "Агент или провайдер не смог сформировать ответ.",
        },
        examples={
            "question": {
                "message": "Сравни две камеры по питанию и подключению.",
                "detail": "detailed",
            }
        },
    ),
)
async def customer_stream(request: ChatRequest, scope: AccountScope) -> StreamingResponse:
    return await stream_chat(account_service(scope), request)


@router.get(
    "/conversations",
    response_model=list[StoredConversation],
    **endpoint_docs(
        "Получить список диалогов покупателя",
        "Возвращает активные диалоги этого аккаунта от новых к старым, с ID и временем последнего обращения. По умолчанию до 30 диалогов.",
        protected=True,
    ),
)
async def list_conversations(
    scope: AccountScope, limit: int = Query(default=30, ge=1, le=100),
) -> list[StoredConversation]:
    return await for_shop(conversation_store, lambda shop: shop.conversations).list_owned(scope, limit)


@router.get(
    "/conversations/{conversation_id}",
    response_model=list[StoredMessage],
    **endpoint_docs(
        "Получить сообщения диалога покупателя",
        "Возвращает сохранённые реплики по ID диалога текущего аккаунта. Ранний контекст может быть свёрнут в служебную сводку.",
        protected=True,
        errors={404: "Диалог не найден, истёк или принадлежит другому аккаунту."},
    ),
)
async def read_conversation(conversation_id: str, scope: AccountScope) -> list[StoredMessage]:
    return await for_shop(conversation_store, lambda shop: shop.conversations).read_owned(conversation_id, scope)


@router.get(
    "/conversations/{conversation_id}/export",
    response_model=ConversationExport,
    **endpoint_docs(
        "Экспортировать сохранённый диалог покупателя",
        "Возвращает ограниченную сохранённую историю и сводку активного диалога аккаунта.",
        protected=True, errors={404: "Диалог недоступен этому аккаунту."},
    ),
)
async def export_conversation(conversation_id: str, scope: AccountScope) -> ConversationExport:
    return await for_shop(conversation_store, lambda shop: shop.conversations).export_owned(conversation_id, scope)


@router.delete(
    "/conversations/{conversation_id}",
    status_code=204,
    **endpoint_docs(
        "Удалить сохранённый диалог покупателя",
        "Удаляет диалог и связанные записи истории, аналитики и операторской очереди. Ответ 204 без тела.",
        protected=True, errors={404: "Диалог недоступен этому аккаунту.", 409: "Диалог обрабатывается."},
    ),
)
async def delete_conversation(conversation_id: str, scope: AccountScope) -> None:
    await for_shop(conversation_store, lambda shop: shop.conversations).delete_owned(conversation_id, scope)


@router.post(
    "/operator-requests",
    status_code=202,
    response_model=OperatorTicket,
    **endpoint_docs(
        "Создать заявку из личного кабинета",
        "Создаёт заявку по диалогу авторизованного покупателя. Укажите причину и `conversation_id`. "
        "Ответ 202 подтверждает добавление в очередь. Без `conversation_id` API возвращает 422.",
        protected=True,
        errors={
            404: "Диалог не найден, истёк или принадлежит другому аккаунту.",
            503: "Очередь заполнена или хранилище недоступно.",
        },
        examples={
            "handoff": {
                "reason": "Нужна консультация по монтажу.",
                "conversation_id": "conversation-id",
            }
        },
    ),
)
async def request_operator(request: OperatorRequest, scope: AccountScope) -> OperatorTicket:
    if request.conversation_id is None:
        raise HTTPException(status_code=422, detail="Укажите ID диалога.")
    store = for_shop(conversation_store, lambda shop: shop.conversations)
    await store.validate_existing(scope, request.conversation_id)
    try:
        async with store.durable_turn(request.conversation_id):
            await store.validate_existing(scope, request.conversation_id)
            return await for_shop(operator_handoff_queue, lambda shop: shop.operator_queue).create(request)
    except HandoffQueueFull as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

@router.post(
    "/cart-quote",
    response_model=StorefrontQuote,
    **endpoint_docs(
        "Получить актуальный расчёт корзины",
        "По `cart_id` запрашивает у подключённого сервиса магазина сумму, скидки и итог. Магазин проверяет принадлежность корзины покупателю.",
        protected=True,
        errors={
            404: "Корзина недоступна этому покупателю.",
            503: "Сервис расчёта не настроен или не ответил.",
        },
        examples={"cart": {"cart_id": "cart-202"}},
    ),
)
async def cart_quote(
    request: StorefrontQuoteInput, scope: AccountScope,
    account_id: CustomerID,
) -> StorefrontQuote:
    try:
        return await fetch_storefront_quote(account_id, request.cart_id)
    except StorefrontCartNotFound as exc:
        raise HTTPException(status_code=404, detail="Корзина не найдена.") from exc
    except StorefrontQuoteUnavailable as exc:
        raise HTTPException(status_code=503, detail="Расчёт магазина временно недоступен.") from exc


@router.get(
    "/operator-requests/{ticket_id}",
    response_model=OperatorTicket,
    **endpoint_docs(
        "Проверить статус заявки покупателя",
        "Возвращает состояние `queued_local` или `accepted`. Для доступа заявка должна быть привязана к активному диалогу этого аккаунта.",
        protected=True,
        errors={404: "Заявка или доступный диалог не найдены."},
    ),
)
async def read_operator_request_status(ticket_id: str, scope: AccountScope) -> OperatorTicket:
    ticket = await for_shop(operator_handoff_queue, lambda shop: shop.operator_queue).get_pending(ticket_id)
    if ticket is None or ticket.conversation_id is None:
        raise HTTPException(status_code=404, detail="Заявка не найдена или истекла.")
    await for_shop(conversation_store, lambda shop: shop.conversations).read_owned(ticket.conversation_id, scope)
    return ticket
