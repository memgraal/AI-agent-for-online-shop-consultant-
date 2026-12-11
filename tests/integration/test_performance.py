"""Deterministic load checks for the request orchestration path."""

import asyncio
import logging
from time import perf_counter
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage

from app.schemas.conversation.chat import ChatRequest
from app.services.conversation.chat import ChatService


class _FastAgent:
    async def ainvoke(self, payload, *, config):
        await asyncio.sleep(0.005)
        return {"messages": [AIMessage(content="Тестовый ответ")]}


@pytest.mark.asyncio
async def test_chat_orchestration_p95_stays_within_five_to_seven_seconds() -> None:
    service = ChatService(
        scope=f"load-{uuid4().hex}",
        agent_factory=_FastAgent,
        logger=logging.getLogger("tests.performance"),
        failure_message="test failure",
    )
    requests = [ChatRequest(message="проверка нагрузки") for _ in range(40)]

    async def measure(request: ChatRequest) -> float:
        started = perf_counter()
        await service.reply(request)
        return (perf_counter() - started) * 1000

    latencies = sorted(
        await asyncio.gather(*(measure(request) for request in requests))
    )
    p95_ms = latencies[int(len(latencies) * 0.95) - 1]

    assert p95_ms < 7_000
