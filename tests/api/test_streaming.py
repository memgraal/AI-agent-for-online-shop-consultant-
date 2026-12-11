import asyncio
import logging

import pytest
from fastapi import HTTPException

from langchain_core.messages import AIMessage, AIMessageChunk

from app.schemas.conversation.chat import ChatRequest
from app.services.conversation.chat import ChatService
from app.services.conversation.conversations import ConversationStore
from app.services.runtime.capacity.model_capacity import ModelOverloadedError


class ChunkedGraph:
    async def astream_events(self, _input_value, *, config, version):
        assert config["recursion_limit"] > 0
        assert version == "v2"
        for value in ("Первый фрагмент", " и второй."):
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content=value)},
            }

        yield {"event": "on_chain_end", "parent_ids": [], "data": {
            "output": {"messages": [AIMessage(content="Проверенный ответ")]}
        }}


async def test_chat_deadline_cancels_both_response_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services.conversation import chat as chat_module

    cancelled: list[str] = []

    class SlowAgent:
        async def ainvoke(self, payload: object, *, config: object) -> object:
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.append("reply")

        async def astream_events(self, payload: object, *, config: object, version: str):
            try:
                yield {"event": "on_tool_start", "name": "search_catalog"}
                await asyncio.sleep(10)
            finally:
                cancelled.append("stream")

    monkeypatch.setattr(chat_module.settings, "chat_turn_timeout_seconds", 0.1)
    monkeypatch.setattr(chat_module, "conversation_store", ConversationStore(max_sessions=1))
    service = ChatService(
        scope="customer", agent_factory=SlowAgent,
        logger=logging.getLogger(__name__), failure_message="test failure",
    )
    request = ChatRequest(message="Подбери модель")
    with pytest.raises(HTTPException) as timeout:
        await service.reply(request)
    assert timeout.value.status_code == 504
    result = [event async for event in service.stream_events(request)]
    assert result[-1][0] == "error"
    assert result[-1][1]["code"] == "deadline_exceeded"
    assert cancelled == ["reply", "stream"]


@pytest.mark.parametrize("streaming", [False, True])
async def test_chat_returns_retrieved_excerpt_if_model_cannot_finish(
    monkeypatch: pytest.MonkeyPatch, streaming: bool
) -> None:
    from langchain_core.messages import BaseMessage, ToolMessage
    from langchain_core.tools import BaseTool, tool

    from app.agents.common import build_tool_agent, model_node
    from app.agents.state import AssistantState
    from app.services.conversation import chat as chat_module

    @tool
    async def search_knowledge_base() -> str:
        """Return synthetic document evidence."""
        return repr({"results": [{
            "title": "Инструкция", "snippet": "Автономность 36 часов. ФИО: Тестовый Человек",
            "page": 2, "url": "https://example.test/manual", "source": "uploaded_document",
        }]})

    class SlowSynthesis:
        def bind_tools(self, tools: list[BaseTool], **kwargs: object) -> "SlowSynthesis":
            return self

        async def ainvoke(self, messages: list[BaseMessage], **kwargs: object) -> AIMessage:
            if isinstance(messages[-1], ToolMessage):
                await asyncio.sleep(10)
            return AIMessage(content="", tool_calls=[{
                "name": search_knowledge_base.name, "args": {}, "id": "test-evidence",
            }])

    def select(_state: AssistantState) -> list[BaseTool]:
        return [search_knowledge_base]

    graph = build_tool_agent(
        model_node(SlowSynthesis(), "Проверь документ", tool_selector=select),
        [search_knowledge_base], tool_selector=select,
    )
    store = ConversationStore()
    monkeypatch.setattr(chat_module, "conversation_store", store)
    monkeypatch.setattr(chat_module.settings, "chat_turn_timeout_seconds", 0.6)
    service = ChatService(
        scope="customer", agent_factory=lambda: graph,
        logger=logging.getLogger(__name__), failure_message="test failure",
    )
    request = ChatRequest(message="Сколько устройство работает от аккумулятора?")
    if streaming:
        events = [event async for event in service.stream_events(request)]
        assert [name for name, _ in events] == ["progress", "token", "done"]
        answer = events[1][1]["text"]
        conversation_id = events[2][1]["conversation_id"]
    else:
        reply = await service.reply(request)
        answer, conversation_id = reply.answer, reply.conversation_id
    assert "Автономность 36 часов" in answer
    assert "стр. 2" in answer and "https://example.test/manual" in answer
    assert "Тестовый Человек" not in answer
    _, history = store.start_or_load("customer", conversation_id, [])
    assert history[-1]["content"] == answer


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("failure", ["timeout", "connection"])
async def test_chat_returns_catalog_cards_when_provider_fails_after_lookup(
    monkeypatch: pytest.MonkeyPatch, streaming: bool, failure: str
) -> None:
    import httpx2
    from langchain_core.messages import BaseMessage, ToolMessage
    from langchain_core.tools import BaseTool, tool
    from openai import APIConnectionError

    from app.agents.common import build_tool_agent, model_node
    from app.agents.state import AssistantState
    from app.services.conversation import chat as chat_module

    @tool
    async def search_catalog() -> str:
        """Return synthetic catalog evidence."""
        return repr({"results": [
            {"name": "Камера", "sku": "CAT-1", "url": "https://example.test/camera"}
        ]})

    class InterruptedSynthesis:
        def bind_tools(self, tools: list[BaseTool]) -> "InterruptedSynthesis":
            return self

        async def ainvoke(self, messages: list[BaseMessage], *, max_tokens: int) -> AIMessage:
            if isinstance(messages[-1], ToolMessage):
                if failure == "connection":
                    raise APIConnectionError(request=httpx2.Request("POST", "https://model.example.test"))
                await asyncio.sleep(10)
            return AIMessage(content="", tool_calls=[
                {"name": search_catalog.name, "args": {}, "id": "test-evidence"}
            ])

    def select(_state: AssistantState) -> list[BaseTool]:
        return [search_catalog]

    graph = build_tool_agent(
        model_node(InterruptedSynthesis(), "Проверь каталог", tool_selector=select),
        [search_catalog], tool_selector=select,
    )
    store = ConversationStore()
    monkeypatch.setattr(chat_module, "conversation_store", store)
    monkeypatch.setattr(chat_module.settings, "chat_turn_timeout_seconds", 0.6)
    service = ChatService(
        scope="customer", agent_factory=lambda: graph,
        logger=logging.getLogger(__name__), failure_message="test failure",
    )
    request = ChatRequest(message="Подбери камеру")
    if streaming:
        events = [event async for event in service.stream_events(request)]
        assert [name for name, _ in events] == ["progress", "token", "done"]
        answer = events[1][1]["text"]
        conversation_id = events[2][1]["conversation_id"]
    else:
        result = await service.reply(request)
        answer, conversation_id = result.answer, result.conversation_id
    assert "CAT-1" in answer and "https://example.test/camera" in answer
    _, history = store.start_or_load("customer", conversation_id, [])
    assert history[-1]["content"] == answer


async def test_streaming_emits_only_authoritative_graph_output(monkeypatch):
    import app.services.conversation.chat as chat_module

    monkeypatch.setattr(chat_module, "conversation_store", ConversationStore())
    service = ChatService(
        scope="customer",
        agent_factory=ChunkedGraph,
        logger=logging.getLogger("test.streaming"),
        failure_message="ошибка",
    )

    events = [event async for event in service.stream_events(ChatRequest(message="Вопрос"))]

    tokens = [payload["text"] for name, payload in events if name == "token"]
    assert tokens == ["Проверенный ответ"]
    assert events[-1][0] == "done"


async def test_streaming_reports_retryable_overload_event(monkeypatch):
    import app.services.conversation.chat as chat_module

    monkeypatch.setattr(chat_module, "conversation_store", ConversationStore())

    class OverloadedGraph:
        async def astream_events(self, *_args, **_kwargs):
            raise ModelOverloadedError("internal queue state")
            yield  # Preserve async-generator shape.

    service = ChatService(
        scope="customer",
        agent_factory=OverloadedGraph,
        logger=logging.getLogger("test.streaming"),
        failure_message="ошибка",
    )
    events = [event async for event in service.stream_events(ChatRequest(message="Вопрос"))]

    assert events == [(
        "error",
        {
            "code": "overloaded",
            "message": "AI-сервис перегружен. Повторите запрос позже.",
        },
    )]


async def test_streaming_withholds_result_when_history_write_fails(monkeypatch) -> None:
    from app.services.conversation import chat as chat_module

    class FailingStore(ConversationStore):
        async def persist_turn(
            self, scope: str, conversation_id: str, user_text: str, answer: str,
        ) -> None:
            raise RuntimeError("write failed")

    monkeypatch.setattr(chat_module, "conversation_store", FailingStore())
    service = ChatService(
        scope="customer", agent_factory=ChunkedGraph,
        logger=logging.getLogger("test.streaming"), failure_message="ошибка",
    )
    events = [event async for event in service.stream_events(ChatRequest(message="Вопрос"))]
    assert events == [("error", {"message": "ошибка"})]


async def test_catalog_overview_skips_model_for_both_transports(monkeypatch) -> None:
    from app.services.conversation import chat as chat_module

    async def overview() -> list[str]:
        return ["Камеры", "Датчики"]

    def unexpected_model() -> ChunkedGraph:
        raise AssertionError("The overview must not call a model")

    monkeypatch.setattr(chat_module.catalog, "overview", overview)
    monkeypatch.setattr(chat_module, "conversation_store", ConversationStore())
    service = ChatService(
        scope="customer", agent_factory=unexpected_model,
        logger=logging.getLogger("test.streaming"), failure_message="ошибка",
    )
    request = ChatRequest(message="Какие товары есть вообще?")
    result = await service.reply(request)
    assert "Камеры, Датчики" in result.answer
    events = [event async for event in service.stream_events(request)]
    assert events[0] == ("token", {"text": result.answer})
    assert events[-1][0] == "done"


async def test_catalog_overview_respects_disabled_topics(monkeypatch) -> None:
    from app.services.conversation import chat as chat_module

    async def forbidden_lookup() -> list[str]:
        raise AssertionError("Blocked topic must not query the catalog")

    monkeypatch.setattr(chat_module.catalog, "overview", forbidden_lookup)
    monkeypatch.setattr(chat_module, "conversation_store", ConversationStore())
    monkeypatch.setattr(chat_module.content_controls, "disabled_topic_response", lambda _: "Тема отключена.")
    service = ChatService(
        scope="customer", agent_factory=ChunkedGraph,
        logger=logging.getLogger("test.streaming"), failure_message="ошибка",
    )
    request = ChatRequest(message="Что есть в каталоге?")
    assert (await service.reply(request)).answer == "Тема отключена."
    events = [event async for event in service.stream_events(request)]
    assert events[0] == ("token", {"text": "Тема отключена."})
