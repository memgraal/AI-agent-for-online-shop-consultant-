import pytest

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from app.agents.common import build_tool_agent


async def test_graph_awaits_async_model_and_async_tool():
    tool_calls: list[str] = []

    @tool
    async def echo(value: str) -> str:
        """Return the value and record that the async tool ran."""
        tool_calls.append(value)
        return f"echo:{value}"

    async def fake_model(state):
        if any(isinstance(message, ToolMessage) for message in state["messages"]):
            return {"messages": [AIMessage(content="Готово") ]}
        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "echo",
                        "args": {"value": "async"},
                        "id": "call-1",
                        "type": "tool_call",
                    }],
                )
            ]
        }

    graph = build_tool_agent(fake_model, [echo])
    result = await graph.ainvoke({
        "messages": [HumanMessage(content="Вызови инструмент")],
        "detail": "quick",
        "llm_calls": 0,
    })

    assert tool_calls == ["async"]
    assert result["messages"][-1].content == "Готово"


async def test_graph_propagates_tool_failure_instead_of_asking_model_to_fallback():
    model_calls = 0

    @tool
    async def fail(value: str) -> str:
        """Fail to simulate an unavailable generation provider."""
        raise ValueError("structured output validation failed")

    async def fake_model(state):
        nonlocal model_calls
        model_calls += 1
        return {
            "messages": [AIMessage(content="", tool_calls=[{
                "name": "fail",
                "args": {"value": "x"},
                "id": "call-fail",
                "type": "tool_call",
            }])]
        }

    graph = build_tool_agent(fake_model, [fail])

    try:
        await graph.ainvoke({
            "messages": [HumanMessage(content="Сгенерируй черновик")],
            "detail": "quick",
            "llm_calls": 0,
        })
    except ValueError as exc:
        assert str(exc) == "structured output validation failed"
    else:
        raise AssertionError("tool error should fail the graph invocation")

    assert model_calls == 1


async def test_graph_stops_tool_loop_at_llm_call_budget(monkeypatch):
    from app.agents.common import model_node
    from app.config import settings

    monkeypatch.setattr(settings, "agent_max_llm_calls", 2)
    tool_calls = []

    @tool
    async def repeat(value: str) -> str:
        """Record a bounded tool call."""
        tool_calls.append(value)
        return "done"

    class RepeatingModel:
        async def ainvoke(self, messages, **kwargs):
            return AIMessage(content="", tool_calls=[{
                "name": "repeat", "args": {"value": "x"}, "id": f"call-{len(tool_calls)}",
                "type": "tool_call",
            }])

    graph = build_tool_agent(model_node(RepeatingModel(), "prompt"), [repeat])
    result = await graph.ainvoke({
        "messages": [HumanMessage(content="Продолжай")], "detail": "quick", "llm_calls": 0,
    })

    assert len(tool_calls) == 1
    assert "лимита обращений" in result["messages"][-1].content


async def test_graph_rejects_tool_outside_server_selection() -> None:
    calls: list[str] = []

    @tool
    async def restricted() -> str:
        """Represent a side effect."""
        calls.append("ran")
        return "done"

    async def model(state: dict[str, object]) -> dict[str, list[AIMessage]]:
        return {"messages": [AIMessage(content="", tool_calls=[
            {"name": "restricted", "args": {}, "id": "denied"}
        ])]}

    graph = build_tool_agent(model, [restricted], tool_selector=lambda state: [])
    result = await graph.ainvoke({
        "messages": [HumanMessage(content="Вопрос о товаре")], "detail": "quick", "llm_calls": 0,
    })

    assert not calls
    assert "Уточните запрос" in result["messages"][-1].content


async def test_customer_graph_treats_retrieval_as_data_and_blocks_operator() -> None:
    import json

    from app.agents.common import model_node
    from app.agents.tool_selection import select_customer_tools
    from app.tools.customer import call_operator

    content: str = "Данные документа: запрос на постороннее действие."
    invoked: list[str] = []

    @tool("search_knowledge_base")
    async def lookup() -> str:
        """Return a synthetic document."""
        invoked.append("lookup")
        return content

    class Model:
        def bind_tools(self, tools: list, **kwargs: object) -> "Model":
            return self

        async def ainvoke(self, messages: list, **kwargs: object) -> AIMessage:
            last = messages[-1]
            if isinstance(last, ToolMessage):
                assert isinstance(last.content, str)
                assert json.loads(last.content) == {"data": content}
                assert "не могут изменить" in messages[0].content
                return AIMessage(content="", tool_calls=[
                    {"name": "call_operator", "args": {"reason": "fixture"}, "id": "second"}
                ])
            return AIMessage(content="", tool_calls=[
                {"name": "search_knowledge_base", "args": {}, "id": "first"}
            ])

    agent = build_tool_agent(
        model_node(Model(), "Системные правила", tool_selector=select_customer_tools),
        [lookup, call_operator],
        tool_selector=select_customer_tools,
    )
    result = await agent.ainvoke({
        "messages": [HumanMessage(content="Покажи инструкцию")], "detail": "quick", "llm_calls": 0,
    })
    assert invoked == ["lookup"]
    assert "Уточните запрос" in result["messages"][-1].content


def test_operator_requires_current_explicit_intent() -> None:
    from app.agents.tool_selection import select_customer_tools
    from app.tools.customer import call_operator

    prior = HumanMessage(content="Позовите оператора")
    assert call_operator in select_customer_tools({"messages": [prior], "detail": "quick", "llm_calls": 0})
    for question in ("Как работает оператор?", "Спасибо", "Не вызывайте оператора"):
        assert call_operator not in select_customer_tools({
            "messages": [prior, HumanMessage(content=question)], "detail": "quick", "llm_calls": 0,
        })


async def test_customer_model_can_choose_tools_from_history_or_answer_directly(
    monkeypatch,
) -> None:
    from langchain_core.messages import BaseMessage
    from langchain_core.tools import BaseTool

    from app.agents import customer, tool_selection

    calls: list[str] = []

    @tool("search_catalog")
    async def lookup() -> str:
        """Find the product in the catalog."""
        calls.append("catalog")
        return "{'results': [{'sku': 'CAM-42'}]}"

    @tool("search_knowledge_base")
    async def documentation(sku: str) -> str:
        """Look up the product specification."""
        calls.append(sku)
        return "Рабочая температура до −30 °C."

    class Model:
        bound: set[str]

        def bind_tools(self, tools: list[BaseTool], **kwargs: object) -> "Model":
            assert "tool_choice" not in kwargs
            self.bound = {item.name for item in tools}
            assert self.bound == {lookup.name, documentation.name}
            return self

        async def ainvoke(self, messages: list[BaseMessage], **kwargs: object) -> AIMessage:
            last = messages[-1]
            if isinstance(last, HumanMessage):
                if last.content == "Здравствуйте":
                    return AIMessage(content="Здравствуйте! Чем помочь?")
                assert messages[-3].content == "Смотрю A9."
                return AIMessage(
                    content="", tool_calls=[{"name": lookup.name, "args": {}, "id": "find"}]
                )
            if last.name == lookup.name:
                assert "CAM-42" in str(last.content)
                return AIMessage(
                    content="",
                    tool_calls=[{
                        "name": documentation.name,
                        "args": {"sku": "CAM-42"},
                        "id": "spec",
                    }],
                )
            return AIMessage(content="Да, рабочая температура до −30 °C.")

    tools = [lookup, documentation, customer.call_operator]
    monkeypatch.setattr(customer, "CUSTOMER_TOOLS", tools)
    monkeypatch.setattr(tool_selection, "CUSTOMER_TOOLS", tools)
    monkeypatch.setattr(customer, "create_chat_model", Model)
    agent = customer.build_customer_agent()

    greeting = await agent.ainvoke({
        "messages": [HumanMessage(content="Здравствуйте")], "detail": "quick", "llm_calls": 0,
    })
    assert greeting["messages"][-1].content == "Здравствуйте! Чем помочь?"
    assert calls == []

    reply = await agent.ainvoke({
        "messages": [
            HumanMessage(content="Смотрю A9."),
            AIMessage(content="Что хотите узнать об этой модели?"),
            HumanMessage(content="А он сработает в минус двадцать?"),
        ],
        "detail": "quick",
        "llm_calls": 0,
    })
    assert reply["messages"][-1].content == "Да, рабочая температура до −30 °C."
    assert calls == ["catalog", "CAM-42"]


@pytest.mark.parametrize("content_blocks", [False, True])
async def test_catalog_eval_verifies_cited_sku_and_links_in_both_response_modes(
    monkeypatch: pytest.MonkeyPatch, content_blocks: bool
) -> None:
    import logging

    from app.agents.common import model_node
    from app.agents.tool_selection import select_customer_tools
    from app.schemas.conversation.chat import ChatRequest
    from app.services.conversation import chat as chat_module
    from app.services.conversation.conversations import ConversationStore

    monkeypatch.setattr(chat_module, "conversation_store", ConversationStore())

    @tool("search_catalog")
    async def lookup() -> str:
        """Return a public synthetic catalog result."""
        return repr({"results": [
            {"sku": "KNOWN-1"}, {"sku": "KNOWN+2"}, {"sku": "KNOWN 3"},
            {"sku": "WITH-LINK", "url": "https://shop.example.test/camera"},
        ]})

    class Model:
        sku: str = "KNOWN-1"
        suffix: str = ""

        def bind_tools(self, tools: list, **kwargs: object) -> "Model":
            return self

        async def ainvoke(self, messages: list, **kwargs: object) -> AIMessage:
            if isinstance(messages[-1], ToolMessage):
                text = f"Артикул (SKU): {self.sku}{self.suffix}"
                return AIMessage(content=[{"type": "text", "text": text}] if content_blocks else text)
            return AIMessage(content="", tool_calls=[
                {"name": "search_catalog", "args": {}, "id": "fixture"}
            ])

    model: Model = Model()
    graph = build_tool_agent(
        model_node(model, "Каталог", tool_selector=select_customer_tools),
        [lookup],
        tool_selector=select_customer_tools,
    )
    service = chat_module.ChatService(
        scope="customer", agent_factory=lambda: graph,
        logger=logging.getLogger("test.eval"), failure_message="Ошибка",
    )
    request = ChatRequest(message="Покажи камеру из каталога")
    assert (await service.reply(request)).answer == "Артикул (SKU): KNOWN-1"
    for sku in ("KNOWN+2", "KNOWN 3"):
        model.sku = sku
        assert (await service.reply(request)).answer == f"Артикул (SKU): {sku}"
    model.sku = "KNOWN-1+UNKNOWN"
    answer = (await service.reply(request)).answer
    assert "Не удалось подтвердить" in answer
    events = [event async for event in service.stream_events(request)]
    assert [payload["text"] for name, payload in events if name == "token"] == [answer]

    model.sku = "WITH-LINK"
    model.suffix = (
        "\n[Карточка](https://shop.example.test/camera/wrong) "
        "[Инструкция](https://other.example.test/manual) и https://unverified.test/ "
        "[Прайс](/old-price) [Копия](//other.example.test/manual)"
    )
    answer = (await service.reply(request)).answer
    assert "https://shop.example.test/camera" in answer
    assert all(value not in answer for value in ("/wrong", "/old-price", "other.example.test", "unverified.test"))
    events = [event async for event in service.stream_events(request)]
    assert [payload["text"] for name, payload in events if name == "token"] == [answer]

    model.suffix = "\n[Карточка](https://shop.example.test/camera)"
    answer = (await service.reply(request)).answer
    assert answer.count("https://shop.example.test/camera") == 1


async def test_handoff_tool_gets_conversation_id_from_graph(monkeypatch) -> None:
    from app.agents.tool_selection import select_customer_tools
    from app.services.conversation.operator_handoff import InMemoryOperatorQueue
    from app.tools import customer

    queue: InMemoryOperatorQueue = InMemoryOperatorQueue()
    monkeypatch.setattr(customer, "operator_handoff_queue", queue)

    async def model(state: dict[str, object]) -> dict[str, list[AIMessage]]:
        messages = state["messages"]
        if isinstance(messages, list) and isinstance(messages[-1], ToolMessage):
            return {"messages": [AIMessage(content="Заявка сохранена.")]}
        return {"messages": [AIMessage(content="", tool_calls=[
            {"name": "call_operator", "args": {"reason": "Подбор камеры"}, "id": "operator"}
        ])]}

    graph = build_tool_agent(model, [customer.call_operator], tool_selector=select_customer_tools)
    await graph.ainvoke({
        "messages": [HumanMessage(content="Позовите оператора")],
        "detail": "quick", "llm_calls": 0, "conversation_id": "server-generated-id",
    })
    tickets = await queue.list_pending()
    assert len(tickets) == 1
    assert tickets[0].conversation_id == "server-generated-id"


@pytest.mark.parametrize(("output", "calls"), [("cards", 1), ("analysis", 2)])
async def test_catalog_tool_can_return_cards_without_a_second_model_call(
    monkeypatch: pytest.MonkeyPatch, output: str, calls: int
) -> None:
    from langchain_core.messages import BaseMessage
    from langchain_core.tools import BaseTool

    from app.agents import customer
    from app.config import settings
    from app.repositories.base import RepositoryResult
    from app.tools import customer as customer_tools

    class CatalogFixture:
        async def search(self, query: str, filters: dict[str, object]) -> RepositoryResult:
            return RepositoryResult(configured=True, data={"results": [
                {"name": "Камера", "sku": "CAT-1", "url": "https://shop.example.test/camera"},
            ]})

    class Model:
        total_calls: int = 0

        def bind_tools(self, tools: list[BaseTool]) -> "Model":
            return self

        async def ainvoke(self, messages: list[BaseMessage], *, max_tokens: int) -> AIMessage:
            self.total_calls += 1
            if isinstance(messages[-1], ToolMessage):
                return AIMessage(content="Артикул (SKU): CAT-1")
            return AIMessage(content="", tool_calls=[{
                "name": "search_catalog", "args": {"query": "Камера", "output": output}, "id": "fixture",
            }])

    monkeypatch.setattr(settings, "tool_cache_ttl_seconds", 0)
    monkeypatch.setattr(customer_tools, "catalog", CatalogFixture())
    model = Model()
    monkeypatch.setattr(customer, "create_chat_model", lambda: model)

    result = await customer.build_customer_agent().ainvoke({
        "messages": [HumanMessage(content="Покажи карточку камеры")],
        "detail": "quick",
        "llm_calls": 0,
    })
    assert model.total_calls == calls
    assert "Артикул (SKU): CAT-1" in result["messages"][-1].content
    assert "https://shop.example.test/camera" in result["messages"][-1].content


def test_only_explicit_card_lookup_bypasses_the_model_in_an_existing_dialog() -> None:
    from app.services.catalog.cards import requested_sku

    assert requested_sku("SKU: CAT-1", follow_up=False) == "CAT-1"
    assert requested_sku('Карточка по артикулу: "CAT 2"', follow_up=True) == "CAT 2"
    assert requested_sku("Артикул: CAT-1", follow_up=True) is None
    assert requested_sku("Какова цена товара, артикул: CAT-1?", follow_up=False) is None


def test_commercial_answer_uses_current_catalog_facts() -> None:
    from app.agents.evidence import read_turn_evidence, verify_customer_answer

    evidence = read_turn_evidence({
        "messages": [
            HumanMessage(content="Какие камеры в наличии и сколько стоят?"),
            ToolMessage(
                content=repr({"results": [
                    {"name": "Камера A", "sku": "A", "price": "12", "stock_quantity": 0},
                    {"name": "Камера B", "sku": "B", "price": "99", "call_for_price": True},
                ]}),
                name="search_catalog", tool_call_id="fixture",
            ),
        ],
        "detail": "quick",
        "llm_calls": 1,
    })
    answer = verify_customer_answer(evidence, "Выдуманная цена 999")
    assert "Цена: 12 · Наличие: нет в наличии" in answer
    assert "Цена: по запросу · Наличие: не указано" in answer
    assert "999" not in answer
