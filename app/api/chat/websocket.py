import asyncio
from collections import Counter
import json
import logging
import re
from collections.abc import Callable
from time import perf_counter
from uuid import uuid4

from fastapi import HTTPException, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.config import settings
from app.schemas.conversation.chat import WebSocketChatRequest
from app.services.conversation.chat import ChatService
from app.services.logging import log_event, request_id_context
from app.services.runtime.capacity.model_capacity import ModelOverloadedError
from app.services.runtime.capacity.rate_limit import RateLimiterUnavailable, rate_limiter
from app.shop_context import for_shop

logger = logging.getLogger("app.api.customer_chat")
_ACTIVE_SOCKETS: Counter[str] = Counter()


def _request_id(value: object) -> str:
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9._-]{1,64}", value):
        return value
    return str(uuid4())


async def _send_ws_error(
    websocket: WebSocket,
    request_id: str,
    *,
    code: str,
    message: str,
) -> None:
    await websocket.send_json(
        {
            "type": "error",
            "request_id": request_id,
            "code": code,
            "message": message,
        }
    )


async def _send_stream_events(
    websocket: WebSocket,
    service: ChatService,
    request: WebSocketChatRequest,
    request_id: str,
    active_conversation_id: str | None,
) -> tuple[str | None, bool]:
    """Forward service events as JSON and return the conversation status."""
    completed = False
    async for event_name, event_payload in service.stream_events(request):
        if event_name == "done":
            active_conversation_id = event_payload.get(
                "conversation_id",
                active_conversation_id,
            )
            completed = True

        payload = {
            "type": event_name,
            "request_id": request_id,
            **event_payload,
        }
        if event_name == "error":
            payload["code"] = event_payload.get("code", "request_failed")
        await websocket.send_json(payload)

        if event_name == "error":
            break

    return active_conversation_id, completed


async def _process_frame(
    websocket: WebSocket,
    service_factory: Callable[[], ChatService],
    payload: object,
    request_id: str,
    active_conversation_id: str | None,
    started: float,
) -> str | None:
    try:
        request = WebSocketChatRequest.model_validate(payload)
    except ValidationError as exc:
        log_event(
            logger,
            logging.WARNING,
            "chat.websocket_invalid_request",
            agent="customer",
            error_type=type(exc).__name__,
        )
        await _send_ws_error(
            websocket,
            request_id,
            code="invalid_request",
            message="Проверьте формат сообщения и обязательные поля.",
        )
        return active_conversation_id

    if active_conversation_id is not None:
        if request.conversation_id not in (None, active_conversation_id):
            await _send_ws_error(
                websocket,
                request_id,
                code="conversation_mismatch",
                message=(
                    "Это WebSocket-соединение уже привязано к другому "
                    "диалогу. Откройте новое соединение."
                ),
            )
            return active_conversation_id
        request.conversation_id = active_conversation_id

    log_event(
        logger,
        logging.INFO,
        "chat.websocket_request_started",
        agent="customer",
        history_count=len(request.history),
        message_chars=len(request.message),
        detail=request.detail,
    )

    service = service_factory()
    if request.stream:
        active_conversation_id, completed = await _send_stream_events(
            websocket,
            service,
            request,
            request_id,
            active_conversation_id,
        )
        event = (
            "chat.websocket_request_completed"
            if completed
            else "chat.websocket_request_failed"
        )
        log_event(
            logger,
            logging.INFO if completed else logging.ERROR,
            event,
            agent="customer",
            duration_ms=round((perf_counter() - started) * 1000, 2),
            error_type=None if completed else "StreamError",
        )
        return active_conversation_id

    result = await service.reply(request)
    active_conversation_id = result.conversation_id
    await websocket.send_json(
        {
            "type": "result",
            "request_id": request_id,
            "answer": result.answer,
            "conversation_id": result.conversation_id,
        }
    )
    log_event(
        logger,
        logging.INFO,
        "chat.websocket_request_completed",
        agent="customer",
        answer_chars=len(result.answer),
        duration_ms=round((perf_counter() - started) * 1000, 2),
    )
    return active_conversation_id


async def _handle_ws_request(
    websocket: WebSocket,
    payload: object,
    active_conversation_id: str | None,
    service_factory: Callable[[], ChatService],
) -> str | None:
    """Validate and process one WebSocket frame, preserving its trace ID."""
    raw_request_id = payload.get("request_id") if isinstance(payload, dict) else None
    request_id = _request_id(raw_request_id)
    request_token = request_id_context.set(request_id)
    started = perf_counter()

    try:
        return await _process_frame(
            websocket,
            service_factory,
            payload,
            request_id,
            active_conversation_id,
            started,
        )
    except HTTPException as exc:
        log_event(
            logger,
            logging.WARNING,
            "chat.websocket_request_failed",
            agent="customer",
            status_code=exc.status_code,
            duration_ms=round((perf_counter() - started) * 1000, 2),
            error_type=type(exc).__name__,
        )
        code = {404: "conversation_not_found", 504: "deadline_exceeded"}.get(
            exc.status_code, "request_failed"
        )
        await _send_ws_error(
            websocket,
            request_id,
            code=code,
            message=(
                str(exc.detail)
                if isinstance(exc.detail, str)
                else service_factory().failure_message
            ),
        )
        return active_conversation_id
    except ModelOverloadedError as exc:
        log_event(
            logger,
            logging.WARNING,
            "chat.websocket_request_overloaded",
            agent="customer",
            duration_ms=round((perf_counter() - started) * 1000, 2),
            error_type=type(exc).__name__,
        )
        await _send_ws_error(
            websocket,
            request_id,
            code="overloaded",
            message="AI-сервис перегружен. Повторите запрос позже.",
        )
        return active_conversation_id
    except Exception as exc:
        log_event(
            logger,
            logging.ERROR,
            "chat.websocket_request_failed",
            agent="customer",
            duration_ms=round((perf_counter() - started) * 1000, 2),
            error_type=type(exc).__name__,
        )
        await _send_ws_error(
            websocket,
            request_id,
            code="request_failed",
            message=service_factory().failure_message,
        )
        return active_conversation_id
    finally:
        request_id_context.reset(request_token)


async def serve_chat_socket(
    websocket: WebSocket, service_factory: Callable[[], ChatService]
) -> None:
    """Manage a WebSocket connection and dispatch its chat frames."""
    origin = websocket.headers.get("origin", "").rstrip("/")
    origins = for_shop(tuple(settings.cors_origins), lambda shop: shop.config.origins)
    if not origins or ("*" not in origins and origin not in origins):
        log_event(
            logger,
            logging.WARNING,
            "chat.websocket_origin_rejected",
        )
        await websocket.close(code=1008, reason="Origin is not allowed")
        return
    client_key = websocket.client.host if websocket.client else "unknown"
    if (
        _ACTIVE_SOCKETS[client_key] >= settings.api_websocket_max_connections_per_client
        or _ACTIVE_SOCKETS.total() >= settings.api_websocket_max_connections_per_worker
    ):
        await websocket.close(code=1013, reason="Too many connections")
        return

    _ACTIVE_SOCKETS[client_key] += 1
    connection_token = request_id_context.set(str(uuid4()))
    active_conversation_id: str | None = None
    limiter = for_shop(
        getattr(websocket.app.state, "rate_limiter", rate_limiter),
        lambda shop: shop.rate_limiter,
    )
    try:
        await websocket.accept()
        log_event(logger, logging.INFO, "chat.websocket_connected", agent="customer")
        while True:
            try:
                frame = await asyncio.wait_for(
                    websocket.receive(), timeout=settings.api_websocket_idle_timeout_seconds
                )
            except TimeoutError:
                await websocket.close(code=1001, reason="Idle timeout")
                return
            if frame["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(frame.get("code", 1000))
            try:
                allowed, retry_after = await limiter.check(client_key)
            except RateLimiterUnavailable:
                await websocket.close(code=1013, reason="Service temporarily unavailable")
                return
            if not allowed:
                await _send_ws_error(
                    websocket,
                    str(uuid4()),
                    code="rate_limited",
                    message=f"Слишком много запросов. Повторите через {retry_after} сек.",
                )
                await websocket.close(code=1008, reason="Rate limit")
                return

            raw: str | None = frame.get("text")
            if raw is None:
                await websocket.close(code=1003, reason="Expected a text frame")
                return
            limit = settings.api_max_message_bytes
            if len(raw) > limit or len(raw.encode("utf-8")) > limit:
                await websocket.close(code=1009, reason="Frame too large")
                return
            try:
                payload: object = json.loads(raw)
            except (RecursionError, ValueError):
                await _send_ws_error(
                    websocket,
                    str(uuid4()),
                    code="invalid_json",
                    message="Сообщение должно быть корректным JSON.",
                )
                continue
            active_conversation_id = await _handle_ws_request(
                websocket,
                payload,
                active_conversation_id,
                service_factory,
            )
    except WebSocketDisconnect:
        log_event(logger, logging.INFO, "chat.websocket_disconnected", agent="customer")
    finally:
        _ACTIVE_SOCKETS[client_key] -= 1
        if not _ACTIVE_SOCKETS[client_key]:
            del _ACTIVE_SOCKETS[client_key]
        request_id_context.reset(connection_token)
