"""Translate shared chat service results and errors into HTTP responses."""

import asyncio

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from app.schemas.conversation.chat import ChatRequest, ChatResponse
from app.config import settings
from app.services.conversation.chat import DEADLINE_MESSAGE, ChatService
from app.services.runtime.capacity.model_capacity import ModelOverloadedError


async def invoke_chat(service: ChatService, request: ChatRequest) -> ChatResponse:
    try:
        result = await service.reply(request)
        return ChatResponse(answer=result.answer, conversation_id=result.conversation_id)
    except HTTPException:
        raise
    except ModelOverloadedError as exc:
        raise HTTPException(
            status_code=503,
            detail="AI-сервис перегружен. Повторите запрос позже.",
            headers={"Retry-After": "5"},
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=service.failure_message) from exc


async def stream_chat(service: ChatService, request: ChatRequest) -> StreamingResponse:
    deadline = asyncio.get_running_loop().time() + settings.chat_turn_timeout_seconds
    try:
        async with asyncio.timeout_at(deadline):
            await service.validate_stream(request)
        events = service.stream(request, deadline=deadline)
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=DEADLINE_MESSAGE) from exc
    except HTTPException:
        raise
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=service.failure_message) from exc

    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
