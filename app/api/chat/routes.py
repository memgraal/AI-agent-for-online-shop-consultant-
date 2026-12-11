import logging
from functools import lru_cache

from fastapi import APIRouter, WebSocket
from fastapi.responses import StreamingResponse
from langgraph.graph.state import CompiledStateGraph

from app.api.shared.documentation import endpoint_docs
from app.agents.customer import build_customer_agent
from app.api.chat.handlers import invoke_chat, stream_chat
from app.api.shared.contracts import CHAT_PREFIX
from app.api.chat.websocket import serve_chat_socket
from app.schemas.conversation.chat import ChatRequest, ChatResponse
from app.services.conversation.chat import ChatService
from app.shop_context import for_shop

router = APIRouter(prefix=CHAT_PREFIX, tags=["customer chat"])
logger = logging.getLogger("app.api.customer_chat")


@lru_cache(maxsize=1)
def _agent() -> CompiledStateGraph:
    return build_customer_agent()


@lru_cache(maxsize=1)
def _service() -> ChatService:
    return ChatService(
        scope="customer",
        agent_factory=lambda: for_shop(_agent, lambda shop: shop.customer_agent)(),
        logger=logger,
        failure_message="Не удалось получить ответ ИИ-сервиса.",
    )


@router.post(
    "",
    response_model=ChatResponse,
    **endpoint_docs(
        "Ответить посетителю витрины",
        "Отправьте `message`. Сохраните возвращённый `conversation_id` и передайте его в следующем запросе. `quick` просит короткий ответ, `detailed` — подробный с доступными источниками.",
        origin="required",
        errors={
            404: "Диалог не найден, истёк или принадлежит другому аккаунту.",
            409: "В этом диалоге уже обрабатывается запрос. Повторите позже.",
            413: "Превышен размер запроса или бюджет контекста.",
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
async def customer_chat(request: ChatRequest) -> ChatResponse:
    return await invoke_chat(_service(), request)


@router.post(
    "/stream",
    response_class=StreamingResponse,
    **endpoint_docs(
        "Ответить посетителю через SSE",
        "Читает данные как `text/event-stream`. Возможны `progress`, `token` с полным текстом и `done` с ID диалога. Сбой после открытия потока приходит как событие `error`.",
        origin="required",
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
async def customer_chat_stream(request: ChatRequest) -> StreamingResponse:
    return await stream_chat(_service(), request)


@router.websocket("/ws")
async def customer_chat_websocket(websocket: WebSocket) -> None:
    """Handle full-response and token-stream chat frames on one connection.

    Client frames follow ``WebSocketChatRequest``. Responses are JSON objects
    with a ``type`` field: ``result`` for a full answer, or ``progress``,
    ``token`` and ``done`` for streaming. Errors use ``type=error``.
    """
    await serve_chat_socket(websocket, _service)
