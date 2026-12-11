"""Minimal public request API for the in-memory operator queue prototype."""

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.shared.documentation import endpoint_docs
from app.services.conversation.conversations import conversation_store
from app.api.shared.contracts import OPERATOR_PREFIX, OPERATOR_QUEUE_PREFIX
from app.api.shared.auth import require_operator
from app.schemas.conversation.chat import StoredMessage
from app.shop_context import for_shop
from app.schemas.conversation.operator import OperatorRequest, OperatorTicket
from app.services.conversation.operator_handoff import (
    HandoffQueueFull,
    operator_handoff_queue,
    read_ticket_history,
)

router = APIRouter(tags=["operator handoff"])
operator_queue_router = APIRouter(
    prefix=OPERATOR_QUEUE_PREFIX, dependencies=[Depends(require_operator)]
)


@router.post(
    f"{OPERATOR_PREFIX}/requests",
    response_model=OperatorTicket,
    status_code=202,
    **endpoint_docs(
        "Создать заявку оператору с витрины",
        "Добавляет заявку из активного публичного диалога. Передайте причину и ID диалога. Ответ 202 подтверждает сохранение заявки.",
        origin="shop",
        errors={
            404: "Публичный диалог не найден или истёк.",
            503: "Очередь заполнена или временно недоступна.",
        },
        examples={
            "handoff": {
                "reason": "Нужна консультация по монтажу.",
                "conversation_id": "conversation-id",
            }
        },
    ),
)
async def create_operator_request(request: OperatorRequest) -> OperatorTicket:
    if request.conversation_id is None:
        raise HTTPException(status_code=422, detail="Укажите ID публичного диалога.")
    await for_shop(conversation_store, lambda shop: shop.conversations).validate_existing(
        "customer", request.conversation_id
    )
    try:
        return await for_shop(
            operator_handoff_queue, lambda shop: shop.operator_queue
        ).create(request, guest=True)
    except HandoffQueueFull as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@operator_queue_router.get(
    "",
    response_model=list[OperatorTicket],
    **endpoint_docs(
        "Получить очередь оператора",
        "Возвращает только ожидающие заявки магазина, доступного по ключу оператора. По умолчанию до 100 заявок.",
        protected=True,
    ),
)
async def list_waiting_requests(
    limit: int = Query(default=100, ge=1, le=500),
) -> list[OperatorTicket]:
    return await for_shop(
        operator_handoff_queue, lambda shop: shop.operator_queue
    ).list_pending(limit=limit)


@operator_queue_router.post(
    "/{ticket_id}/accept",
    response_model=OperatorTicket,
    **endpoint_docs(
        "Принять заявку оператором",
        "Переводит ожидающую заявку в состояние `accepted` и убирает её из очереди ожидания. Повторное принятие возвращает конфликт.",
        protected=True,
        errors={404: "Заявка не найдена или истекла.", 409: "Заявка уже принята."},
    ),
)
async def accept_operator_request(ticket_id: str) -> OperatorTicket:
    return await for_shop(
        operator_handoff_queue, lambda shop: shop.operator_queue
    ).accept(ticket_id)


@operator_queue_router.get(
    "/{ticket_id}/history",
    response_model=list[StoredMessage],
    **endpoint_docs(
        "Получить историю заявки для оператора",
        "По ключу оператора возвращает доступные реплики диалога из заявки своего магазина. Историю можно читать после принятия.",
        protected=True,
        errors={404: "Заявка или доступный диалог не найдены."},
    ),
)
async def read_operator_request_history(ticket_id: str) -> list[StoredMessage]:
    return await read_ticket_history(ticket_id)


router.include_router(operator_queue_router)
