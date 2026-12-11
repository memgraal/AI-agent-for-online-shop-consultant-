import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from sqlalchemy import text
from sqlalchemy.engine import URL, make_url
from starlette.types import ASGIApp, Message, Scope
from typesafe_sdk import Choice, Noul

from app import main
from app.agents import customer as customer_agent
from app.config import Settings
from app.schemas.shops import ShopConfig
from app.services.knowledge import jev_classification
from app.services.runtime.configuration import prompts as prompt_service
from app.services.runtime.configuration.agent_settings import AgentSettingsStore
from app.services.runtime.shops import Shops
from app.shop_context import current_shop
from app.storage.database import create_database
from app.schemas.content.content_controls import ContentControlsInput
from app.services.runtime.configuration.content_controls import ContentControlsStore


def _config(
    shop: str, agent: str, catalog: str | None = None, faq: str | None = None
) -> ShopConfig:
    return ShopConfig.model_validate(
        {
            "id": shop,
            "origins": [f"https://{shop}.test"],
            "agent_database_url": agent,
            "store_database_url": catalog,
            "faq_database_url": faq,
            "admin_api_key": f"admin-{shop}-" + "0" * 32,
            "storefront_api_key": f"storefront-{shop}-" + "0" * 32,
            "operator_api_key": f"operator-{shop}-" + "0" * 32,
            "catalog_public_url": f"https://{shop}.test",
        }
    )


def test_shop_config_rejects_reused_database_across_roles_and_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://user@db/legacy")
    monkeypatch.setenv("AGENT_DATABASE_URL", "postgresql+asyncpg://user@db/assistant")
    assert Settings().database_url.endswith("/assistant")
    monkeypatch.delenv("AGENT_DATABASE_URL")
    assert Settings().database_url.endswith("/legacy")

    alpha = _config(
        "alpha",
        "postgresql+asyncpg://writer@db/agent",
        "postgresql+asyncpg://reader@db/catalog",
    )
    reused_catalog = _config(
        "beta",
        "postgresql+asyncpg://writer@db/beta",
        faq="postgresql+asyncpg://other@DB:5432/catalog",
    )
    with pytest.raises(RuntimeError, match="separate database"):
        Shops([alpha, reused_catalog])
    beta = _config("beta", "postgresql+asyncpg://writer@db/beta")
    with pytest.raises(RuntimeError, match="distinct admin"):
        Shops([alpha, beta.model_copy(update={"admin_api_key": alpha.admin_api_key})])


@asynccontextmanager
async def _databases(base: URL) -> AsyncIterator[list[str]]:
    names = [f"multishop_{uuid4().hex}" for _ in range(6)]
    _, engine = create_database(base.render_as_string(hide_password=False))
    created: list[str] = []
    try:
        async with engine.connect() as conn:
            await conn.execution_options(isolation_level="AUTOCOMMIT")
            try:
                for name in names:
                    await conn.execute(text(f'CREATE DATABASE "{name}"'))
                    created.append(name)
                yield [
                    base.set(database=name).render_as_string(hide_password=False)
                    for name in names
                ]
            finally:
                for name in created:
                    await conn.execute(text(f'DROP DATABASE "{name}"'))
    finally:
        await engine.dispose()


async def _seed_catalog(url: str, shop: str) -> None:
    _, engine = create_database(url)
    try:
        async with engine.begin() as conn:
            for ddl in (
                """CREATE TABLE "Product" (
                    "Id" int, "Name" text, "Sku" text, "ManufacturerPartNumber" text,
                    "ShortDescription" text, "FullDescription" text, "Price" numeric(18,4),
                    "OldPrice" numeric(18,4), "CallForPrice" bool, "AvailableForPreOrder" bool,
                    "UseMultipleWarehouses" bool, "StockQuantity" int, "Published" bool,
                    "Deleted" bool, "VisibleIndividually" bool)""",
                'CREATE TABLE "Category" ("Id" int, "Name" text, "Published" bool, "Deleted" bool)',
                'CREATE TABLE "Manufacturer" ("Id" int, "Name" text, "Published" bool, "Deleted" bool)',
                'CREATE TABLE "Product_Category_Mapping" ("ProductId" int, "CategoryId" int)',
                'CREATE TABLE "Product_Manufacturer_Mapping" ("ProductId" int, "ManufacturerId" int)',
                'CREATE TABLE "SpecificationAttribute" ("Id" int, "Name" text)',
                'CREATE TABLE "SpecificationAttributeOption" ("Id" int, "Name" text, "SpecificationAttributeId" int)',
                """CREATE TABLE "Product_SpecificationAttribute_Mapping" (
                    "ProductId" int, "SpecificationAttributeOptionId" int, "CustomValue" text,
                    "ShowOnProductPage" bool)""",
                'CREATE TABLE "ProductWarehouseInventory" ("ProductId" int, "StockQuantity" int, "ReservedQuantity" int)',
                """CREATE TABLE "UrlRecord" (
                    "Id" int, "EntityId" int, "EntityName" text, "LanguageId" int, "IsActive" bool, "Slug" text)""",
                """INSERT INTO "Product" VALUES
                    (1, :name, 'SAME-SKU', NULL, '<b>hub</b>', '', 100, 120, false, false, true, 0, true, false, true)""",
                """INSERT INTO "UrlRecord" VALUES (1, 1, 'Product', 0, true, 'hub')""",
                """INSERT INTO "Category" VALUES (1, :name, true, false)""",
                """INSERT INTO "Product_Category_Mapping" VALUES (1, 1)""",
                """INSERT INTO "ProductWarehouseInventory" VALUES (1, 10, 3)""",
                """INSERT INTO "SpecificationAttribute" VALUES (1, 'Питание')""",
                """INSERT INTO "SpecificationAttributeOption" VALUES (1, '12 В', 1)""",
                """INSERT INTO "Product_SpecificationAttribute_Mapping" VALUES (1, 1, NULL, true)""",
            ):
                await conn.execute(text(ddl), {"name": f"hub-{shop}"})
    finally:
        await engine.dispose()


async def _seed_faq(url: str, shop: str) -> None:
    _, engine = create_database(url)
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text("""
                CREATE TABLE faq_candidates (
                    id int, category text, normalized_question text, answer text,
                    frequency int, is_published bool
                )
            """)
            )
            await conn.execute(
                text("""
                INSERT INTO faq_candidates VALUES
                    (1, 'FAQ', 'hub', :answer, 3, true),
                    (2, 'FAQ', 'hub draft', 'unpublished', 5, false)
            """),
                {"answer": f"faq-{shop}"},
            )
    finally:
        await engine.dispose()


async def test_shop_database_failure_and_recovery_are_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    url = os.getenv("TEST_POSTGRES_URL")
    if not url:
        pytest.skip("Requires a disposable TEST_POSTGRES_URL")
    async with _databases(make_url(url)) as urls:
        alpha = _config("alpha", urls[0])
        beta = _config("beta", urls[3])
        beta_database = make_url(urls[3]).database
        assert beta_database is not None and beta_database.startswith("multishop_")
        _, control_engine = create_database(url)

        async def change_availability(enabled: bool) -> None:
            async with control_engine.connect() as control:
                await control.execution_options(isolation_level="AUTOCOMMIT")
                if enabled:
                    await control.execute(text(f'ALTER DATABASE "{beta_database}" ALLOW_CONNECTIONS true'))
                else:
                    await control.execute(text(f'ALTER DATABASE "{beta_database}" ALLOW_CONNECTIONS false'))
                    await control.execute(
                        text("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = :db"),
                        {"db": beta_database},
                    )

        async def wait_for_beta(registry: Shops, ready: bool) -> None:
            async with asyncio.timeout(8):
                while (beta.id in registry.healthy) != ready:
                    await asyncio.sleep(0.05)

        registry = Shops([alpha, beta])
        monkeypatch.setattr(main, "shops", registry)
        monkeypatch.setattr(main.settings, "shop_health_interval_seconds", 0.25)
        try:
            await change_availability(False)
            async with (
                main.app.router.lifespan_context(main.app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=main.app), base_url="http://test",
                ) as client,
            ):
                async def health_for(shop: ShopConfig) -> httpx.Response:
                    return await client.get(
                        "/api/admin/assistant/health",
                        headers={"X-Admin-Key": shop.admin_api_key.get_secret_value()},
                    )

                assert (await client.get("/live")).status_code == 200
                assert (await client.get("/health")).json()["database"] == "degraded"
                assert (await health_for(alpha)).status_code == 200
                assert (await health_for(beta)).status_code == 503

                await change_availability(True)
                await wait_for_beta(registry, True)
                assert (await health_for(beta)).status_code == 200
                await change_availability(False)
                await wait_for_beta(registry, False)
                assert (await health_for(alpha)).status_code == 200
                assert (await health_for(beta)).status_code == 503
                await change_availability(True)
                await wait_for_beta(registry, True)
                assert (await client.get("/health")).json()["database"] == "ok"

                first = registry.runtimes[alpha.id].content_controls
                sessions = registry.runtimes[alpha.id].agent_sessions
                second = ContentControlsStore()
                await second.initialize(sessions)
                await first.save(ContentControlsInput.model_validate({
                    "disabled_topics": [{"label": "Тест", "match_terms": ["контрольная тема"]}],
                    "disabled_topic_message": "Тема отключена",
                }), sessions)
                assert second.disabled_topic_response("контрольная тема") is None
                await second.refresh()
                assert second.disabled_topic_response("контрольная тема") == "Тема отключена"
        finally:
            try:
                await change_availability(True)
            finally:
                await control_engine.dispose()


async def test_busy_request_pool_does_not_remove_healthy_shop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = os.getenv("TEST_POSTGRES_URL")
    if not url:
        pytest.skip("Requires a disposable TEST_POSTGRES_URL")
    monkeypatch.setattr(main.settings, "database_pool_size", 1)
    monkeypatch.setattr(main.settings, "database_max_overflow", 0)
    monkeypatch.setattr(main.settings, "shop_health_interval_seconds", 0.15)
    monkeypatch.setattr(main.settings, "rate_limit_db_timeout_seconds", 0.25)
    async with _databases(make_url(url)) as urls:
        shop = _config("alpha", urls[0])
        registry = Shops([shop])
        monkeypatch.setattr(main, "shops", registry)
        async with (
            main.app.router.lifespan_context(main.app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client,
        ):
            async with registry.runtimes[shop.id].agent_sessions.begin() as session:
                await session.execute(text("SELECT 1"))
                await asyncio.sleep(0.55)
                response = await client.post("/api/chat", headers={"Origin": shop.origins[0]}, json={"message": "Покажи категории"})
                assert response.status_code == 503 and response.headers["Retry-After"] == "1"
                assert (await client.get("/health")).json()["database"] == "ok"
                assert shop.id in registry.healthy
            response = await client.post("/api/chat", headers={"Origin": shop.origins[0]}, json={"message": "Покажи категории"})
            assert response.status_code == 200


async def test_product_classification_reads_each_shops_latest_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = os.getenv("TEST_POSTGRES_URL")
    if not url:
        pytest.skip("Requires a disposable TEST_POSTGRES_URL")

    class FirstChoiceClient:
        async def system_one(
            self, *, state: str, questions: dict[str, Choice | Noul]
        ) -> SimpleNamespace:
            return SimpleNamespace(
                choices={
                    key: SimpleNamespace(choice=next(iter(question.criteria)))
                    for key, question in questions.items() if isinstance(question, Choice)
                },
                nouls={
                    key: SimpleNamespace(noul=0.0)
                    for key, question in questions.items() if isinstance(question, Noul)
                },
            )

    @asynccontextmanager
    async def create_jev_client() -> AsyncIterator[FirstChoiceClient]:
        yield FirstChoiceClient()

    monkeypatch.setattr(jev_classification, "create_jev_client", create_jev_client)
    async with _databases(make_url(url)) as urls:
        alpha, beta = _config("alpha", urls[0]), _config("beta", urls[1])
        monkeypatch.setattr(main, "shops", Shops([alpha, beta]))
        async with (
            main.app.router.lifespan_context(main.app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client,
        ):
            prompts_path = "/api/admin/assistant/prompts"
            alpha_headers = {"X-Admin-Key": alpha.admin_api_key.get_secret_value()}
            beta_headers = {"X-Admin-Key": beta.admin_api_key.get_secret_value()}

            async def classify(headers: dict[str, str]) -> dict[str, object]:
                result = await client.post(
                    "/api/admin/assistant/products/classify", headers=headers,
                    json={"name": "Товар A", "manufacturer": "Пример", "attributes": "Розничная продажа"},
                )
                assert result.status_code == 200, result.text
                return result.json()

            initial_alpha, initial_beta = await asyncio.gather(classify(alpha_headers), classify(beta_headers))
            assert initial_alpha == initial_beta
            revision = (await client.get(prompts_path, headers=alpha_headers)).json()["revision"]
            options = {
                "categories": {"освещение": "Светильники"},
                "product_types": {"торшер": "Напольный светильник"},
                "purposes": {"чтение": "Освещение для чтения"},
            }
            response = await client.put(
                prompts_path + "/profile", headers=alpha_headers,
                json={
                    "revision": revision,
                    "profile": {"name": "Альфа", "specialization": "Свет", "product_classification": options},
                },
            )
            assert response.status_code == 200, response.text
            assert response.json()["profile"]["product_classification"] == options
            updated_alpha, unchanged_beta = await asyncio.gather(classify(alpha_headers), classify(beta_headers))
            assert updated_alpha == {"category": "освещение", "product_type": "торшер", "purpose": "чтение", "tags": []}
            assert unchanged_beta == initial_beta

            cleared = await client.put(
                prompts_path + "/profile", headers=alpha_headers,
                json={"revision": response.json()["revision"], "profile": None},
            )
            assert cleared.status_code == 200, cleared.text
            assert await classify(alpha_headers) == initial_alpha


class _ToolChoosingModel:
    def __init__(
        self, tool_names: frozenset[str] = frozenset(), tool_choice: str | None = None
    ) -> None:
        self.tool_names = tool_names
        self.tool_choice = tool_choice

    def bind_tools(
        self, tools: Sequence[BaseTool], *, tool_choice: str | None = None
    ) -> "_ToolChoosingModel":
        return _ToolChoosingModel(frozenset(tool.name for tool in tools), tool_choice)

    async def ainvoke(self, messages: list[BaseMessage], *, max_tokens: int) -> AIMessage:
        results: list[ToolMessage] = []
        latest_text = ""
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                latest_text = str(message.content)
                break
            if isinstance(message, ToolMessage):
                results.append(message)

        assert ("call_operator" in self.tool_names) == (latest_text == "Позовите оператора")
        if self.tool_choice == "call_operator":
            assert latest_text == "Позовите оператора" and not results
            return self._call("call_operator", {"reason": "Нужна консультация"})
        assert self.tool_choice is None
        if latest_text == "Позовите оператора":
            assert [result.name for result in results] == ["call_operator"]
            return AIMessage(content="Обращение сохранено.")
        if latest_text == "Не вызывайте оператора":
            assert not results
            return AIMessage(content="Хорошо, продолжим в чате.")

        if not results:
            return self._call("search_catalog", {"query": "hub"})
        if len(results) == 1:
            assert "SAME-SKU" in str(results[0].content)
            return self._call(
                "compare_products",
                {"product_ids_or_skus": ["SAME-SKU"], "attributes": ["питание"]},
            )
        if len(results) == 2:
            return self._call("search_knowledge_base", {"query": "hub"})
        prompt_lines = [
            line for line in str(messages[0].content).splitlines()
            if line.startswith((
                "Магазин:", "Специализация:", "Термины каталога:",
                "Настройки магазина Alpha", "Новая инструкция магазина Альфа",
            ))
        ]
        data = [str(json.loads(str(message.content))["data"]) for message in results]
        return AIMessage(content="\n".join(data + prompt_lines))

    def _call(self, name: str, args: dict[str, object]) -> AIMessage:
        assert name in self.tool_names
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": name}])


async def _websocket(application: ASGIApp, origin: str) -> list[Message]:
    scope: Scope = {
        "type": "websocket",
        "scheme": "ws",
        "path": "/api/chat/ws",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"origin", origin.encode())],
        "client": ("127.0.0.1", 1),
        "server": ("test", 80),
        "subprotocols": [],
    }
    incoming = iter(
        [
            {"type": "websocket.connect"},
            {"type": "websocket.receive", "text": '{"message":"А этот зимой потянет?","stream":true}'},
            {"type": "websocket.disconnect", "code": 1000},
        ]
    )
    sent: list[Message] = []

    async def receive() -> Message:
        return next(incoming)

    async def send(message: Message) -> None:
        sent.append(message)

    await application(scope, receive, send)
    return sent


async def test_exact_sku_lookup_uses_its_shop_and_stays_available_without_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.conversation import chat as chat_service

    base = os.getenv("TEST_POSTGRES_URL")
    if not base:
        pytest.skip("Requires a disposable TEST_POSTGRES_URL")

    def unavailable_model() -> None:
        raise RuntimeError("Unavailable test provider")

    monkeypatch.setattr(customer_agent, "create_chat_model", unavailable_model)
    monkeypatch.setattr(chat_service, "create_chat_model", unavailable_model)

    async def unexpected_summary(_self: chat_service.ChatService, _conversation_id: str) -> None:
        raise AssertionError("Exact SKU lookup should not ask the model to summarize history")

    monkeypatch.setattr(chat_service.ChatService, "_summarize_old_history", unexpected_summary)
    async with _databases(make_url(base)) as urls:
        alpha = _config("alpha", urls[0], urls[1])
        beta = _config("beta", urls[3], urls[4])
        await asyncio.gather(_seed_catalog(urls[1], alpha.id), _seed_catalog(urls[4], beta.id))
        _, engine = create_database(urls[1])
        try:
            async with engine.begin() as connection:
                await connection.execute(text("""
                    INSERT INTO "Product" ("Id", "Name", "Sku", "Published", "Deleted", "VisibleIndividually")
                    VALUES (2, 'Числовой SKU', '123456789012', true, false, true),
                           (3, 'Скрытая позиция', 'PRIVATE-SKU', false, false, true),
                           (4, 'Первая позиция', 'DUPLICATE', true, false, true),
                           (5, 'Вторая позиция', 'duplicate', true, false, true)
                """))
                await connection.execute(text("""
                    INSERT INTO "UrlRecord" VALUES (2, 2, 'Product', 0, true, 'numeric')
                """))
        finally:
            await engine.dispose()

        monkeypatch.setattr(main, "shops", Shops([alpha, beta]))
        async with (
            main.app.router.lifespan_context(main.app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client,
        ):
            async def lookup(
                shop: ShopConfig, message: str, *, stream: bool = False, follow_up: bool = False
            ) -> str:
                history = [
                    {"role": role, "content": "Предыдущий диалог"}
                    for role in ("user", "assistant") * 4
                ] if follow_up else []
                response = await client.post(
                    "/api/chat/stream" if stream else "/api/chat",
                    headers={"Origin": shop.origins[0]},
                    json={"message": message, "history": history},
                )
                assert response.status_code == 200, response.text
                return response.text if stream else response.json()["answer"]

            first, second = await asyncio.gather(
                lookup(alpha, "SKU: same-sku"),
                lookup(beta, "Карточка по артикулу: SAME-SKU", stream=True, follow_up=True),
            )
            assert "hub-alpha" in first and "https://alpha.test/hub" in first and "beta.test" not in first
            assert "hub-beta" in second and "https://beta.test/hub" in second and "alpha.test" not in second
            assert "event: done" in second
            numeric = await lookup(alpha, "Артикул (SKU): 123456789012")
            assert "123456789012" in numeric and "https://alpha.test/numeric" in numeric
            for sku in ("hub", "PRIVATE-SKU", "UNKNOWN"):
                assert "нет карточки" in await lookup(alpha, f"SKU: {sku}")
            assert "несколько товаров" in await lookup(alpha, "SKU: duplicate")


async def test_two_shops_isolate_catalog_faq_documents_and_account_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = os.getenv("TEST_POSTGRES_URL", "")
    if not base:
        pytest.skip(
            "Requires a disposable TEST_POSTGRES_URL with permission to create databases"
        )
    monkeypatch.setattr(main.settings, "knowledge_semantic_search", False)
    monkeypatch.setattr(customer_agent, "create_chat_model", _ToolChoosingModel)
    async with _databases(make_url(base)) as urls:
        alpha, beta = (_config("alpha", *urls[:3]), _config("beta", *urls[3:]))
        registry = Shops([alpha, beta])
        monkeypatch.setattr(main, "shops", registry)
        await asyncio.gather(
            _seed_catalog(urls[1], "alpha"),
            _seed_catalog(urls[4], "beta"),
            _seed_faq(urls[2], "alpha"),
            _seed_faq(urls[5], "beta"),
        )
        application = main.app
        async with (
            application.router.lifespan_context(application),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=application), base_url="http://test"
            ) as client,
        ):

            def admin(shop: ShopConfig, *, explicit: bool = True) -> dict[str, str]:
                headers = {"X-Admin-Key": shop.admin_api_key.get_secret_value()}
                if explicit:
                    headers["X-Shop-ID"] = shop.id
                return headers

            def account(shop: ShopConfig) -> dict[str, str]:
                assert shop.storefront_api_key is not None
                return {
                    "X-Shop-ID": shop.id,
                    "X-Customer-ID": "same-customer",
                    "X-Storefront-Key": shop.storefront_api_key.get_secret_value(),
                }

            documents = "/api/admin/assistant/knowledge/documents"
            for shop in (alpha, beta):
                result = await client.post(
                    documents,
                    headers=admin(shop),
                    json={
                        "document_id": "same-id",
                        "title": f"manual-{shop.id}",
                        "text": f"hub manual-{shop.id}",
                    },
                )
                assert result.status_code == 200 and result.json()["version"] == 1
            assert (
                await client.get(documents, headers=admin(alpha, explicit=False))
            ).json()["documents"][0]["title"] == "manual-alpha"
            assert (
                await client.get(
                    documents, headers={**admin(alpha), "X-Shop-ID": "beta"}
                )
            ).status_code == 401
            assert (
                await client.get(
                    documents, headers={**admin(alpha), "Origin": beta.origins[0]}
                )
            ).status_code == 403
            assert (
                await client.post("/api/chat", json={"message": "hub"})
            ).status_code == 403
            settings_url = "/api/admin/assistant/settings"
            settings_snapshot = (
                await client.get(settings_url, headers=admin(alpha))
            ).json()
            alpha_settings = {
                **settings_snapshot["settings"],
                "revision": settings_snapshot["revision"],
            }
            rejected = await client.put(
                settings_url,
                headers=admin(alpha),
                json={**alpha_settings, "llm_base_url": "https://other.test"},
            )
            assert rejected.status_code == 422
            alpha_settings["system_prompts"]["customer"] = "Настройки магазина Alpha"
            assert (
                await client.put(
                    settings_url, headers=admin(alpha), json=alpha_settings
                )
            ).status_code == 200
            beta_settings = (
                await client.get(settings_url, headers=admin(beta))
            ).json()["settings"]
            assert (
                beta_settings["system_prompts"]["customer"]
                != "Настройки магазина Alpha"
            )

            async def stream(shop: ShopConfig) -> httpx.Response:
                return await client.post(
                    "/api/chat/stream",
                    headers={"Origin": shop.origins[0]},
                    json={"message": "А этот зимой потянет?"},
                )

            first_alpha, first_beta = await asyncio.gather(stream(alpha), stream(beta))
            assert "Настройки магазина Alpha" in first_alpha.text
            assert "Настройки магазина Alpha" not in first_beta.text

            assert (await client.get("/admin/prompts")).status_code == 404
            prompts_url = "/api/admin/assistant/prompts"
            role_url = prompts_url + "/customer"
            assert (await client.get(role_url)).status_code == 401
            headers = admin(alpha)
            current = (await client.get(prompts_url, headers=headers)).json()
            role = (await client.get(role_url, headers=headers)).json()
            assert role["text"] == current["prompts"]["customer"]
            second_worker = AgentSettingsStore()
            await second_worker.initialize(registry.runtimes[alpha.id].agent_sessions)
            profile = {
                "name": "Камеры Альфа",
                "specialization": "Только видеокамеры",
                "assortment": "IP-камеры",
                "catalog_terms": ["объектив"],
            }
            profile_saved = await client.put(
                prompts_url + "/profile",
                headers=headers,
                json={"revision": current["revision"], "profile": profile},
            )
            assert profile_saved.status_code == 200, profile_saved.text
            assert profile_saved.json()["prompts"] == current["prompts"]
            before_role_edit = (await client.get(settings_url, headers=headers)).json()
            original_retries = before_role_edit["settings"]["llm_max_retries"]
            edited_retries = (original_retries + 1) % 6
            payload = {
                "revision": profile_saved.json()["revision"],
                "text": "Новая инструкция магазина Альфа",
            }
            saved = await client.patch(role_url, headers=headers, json=payload)
            assert saved.status_code == 200, saved.text
            assert saved.json()["shop_id"] == alpha.id
            assert saved.json()["revision"] == payload["revision"] + 1
            stale_settings = await client.put(
                settings_url,
                headers=headers,
                json={
                    **before_role_edit["settings"],
                    "revision": before_role_edit["revision"],
                    "llm_max_retries": edited_retries,
                },
            )
            assert stale_settings.status_code == 409, stale_settings.text
            assert (
                await client.patch(role_url, headers=headers, json=payload)
            ).status_code == 409
            beta_prompts = (await client.get(prompts_url, headers=admin(beta))).json()
            beta_profile_saved = await client.put(
                prompts_url + "/profile",
                headers=admin(beta),
                json={
                    "revision": beta_prompts["revision"],
                    "profile": {
                        "name": "Отопление Бета",
                        "specialization": "Обогреватели",
                        "catalog_terms": ["тепловентилятор"],
                    },
                },
            )
            assert beta_profile_saved.status_code == 200, beta_profile_saved.text
            alpha_prompts = (await client.get(prompts_url, headers=headers)).json()
            assert alpha_prompts["profile"] == profile
            assert alpha_prompts["prompts"]["admin"] == current["prompts"]["admin"]
            updated_alpha, unchanged_beta = await asyncio.gather(
                stream(alpha), stream(beta)
            )
            assert "Новая инструкция магазина Альфа" in updated_alpha.text
            assert "Только видеокамеры" in updated_alpha.text
            assert "Только видеокамеры" not in unchanged_beta.text
            assert "Термины каталога: объектив" in updated_alpha.text
            assert "Термины каталога: объектив" not in unchanged_beta.text
            assert "Термины каталога: тепловентилятор" in unchanged_beta.text
            assert "Термины каталога: тепловентилятор" not in updated_alpha.text
            with monkeypatch.context() as worker:
                worker.setattr(
                    prompt_service, "active_agent_settings", lambda: second_worker
                )
                assert (
                    "Новая инструкция магазина Альфа"
                    in await prompt_service.resolve_prompt("customer")
                )
                async with prompt_service.prompt_turn():
                    assert "Термины каталога: объектив" in await prompt_service.resolve_prompt("customer")
            current_settings = (await client.get(settings_url, headers=headers)).json()
            assert current_settings["settings"]["llm_max_retries"] == original_retries
            assert (
                current_settings["settings"]["system_prompts"]["customer"]
                == "Новая инструкция магазина Альфа"
            )
            fresh_settings = await client.put(
                settings_url,
                headers=headers,
                json={
                    **current_settings["settings"],
                    "revision": current_settings["revision"],
                    "llm_max_retries": edited_retries,
                },
            )
            assert fresh_settings.status_code == 200, fresh_settings.text
            fresh_snapshot = fresh_settings.json()
            assert fresh_snapshot["revision"] == current_settings["revision"] + 1
            assert fresh_snapshot["settings"]["llm_max_retries"] == edited_retries
            assert (
                fresh_snapshot["settings"]["system_prompts"]["customer"]
                == "Новая инструкция магазина Альфа"
            )

            for shop, other, reply in (
                (alpha, beta, first_alpha),
                (beta, alpha, first_beta),
                (alpha, beta, await stream(alpha)),
            ):
                assert reply.status_code == 200 and "event: done" in reply.text, (
                    reply.text
                )
                assert all(
                    f"{prefix}-{shop.id}" in reply.text
                    for prefix in ("hub", "manual", "faq")
                )
                assert all(
                    f"{prefix}-{other.id}" not in reply.text
                    for prefix in ("hub", "manual", "faq")
                )
                assert f"https://{shop.id}.test/hub" in reply.text
                assert "unpublished" not in reply.text and "12 В" in reply.text
                overview = await client.post(
                    "/api/chat",
                    headers={"Origin": shop.origins[0]},
                    json={"message": "Что есть в каталоге?"},
                )
                assert overview.status_code == 200 and f"hub-{shop.id}" in overview.text

            websocket = await _websocket(application, beta.origins[0])
            assert websocket[0]["type"] == "websocket.accept"
            assert "faq-beta" in str(websocket) and "faq-alpha" not in str(websocket)
            assert (await _websocket(application, "https://unknown.test"))[0][
                "code"
            ] == 1008

            create = await client.post(
                "/api/storefront/chat", headers=account(alpha), json={"message": "hub"}
            )
            assert create.status_code == 200
            conversation_id = create.json()["conversation_id"]
            history_url = f"/api/storefront/chat/conversations/{conversation_id}"
            assert (
                await client.get(history_url, headers=account(alpha))
            ).status_code == 200
            assert (
                await client.get(history_url, headers=account(beta))
            ).status_code == 404
            assert (
                await client.get(
                    "/api/storefront/chat/conversations", headers=account(beta)
                )
            ).json() == []
            ticket_url = "/api/storefront/chat/operator-requests"
            ticket = await client.post(
                ticket_url,
                headers=account(alpha),
                json={
                    "conversation_id": conversation_id,
                    "reason": "Нужна консультация",
                },
            )
            assert ticket.status_code == 202
            exposed = await client.post(
                "/api/operator/requests",
                headers={"Origin": alpha.origins[0]},
                json={"conversation_id": conversation_id, "reason": "Повторная заявка"},
            )
            assert exposed.status_code == 404
            assert "ticket_id" not in exposed.json()
            admin_queue = "/api/admin/assistant/operator-requests"
            assert (await client.get(admin_queue, headers=admin(alpha))).json()[0][
                "ticket_id"
            ] == ticket.json()["ticket_id"]
            assert (await client.get(admin_queue, headers=admin(beta))).json() == []
            assert (
                alpha.operator_api_key is not None and beta.operator_api_key is not None
            )
            alpha_operator = {
                "X-Operator-Key": alpha.operator_api_key.get_secret_value()
            }
            beta_operator = {"X-Operator-Key": beta.operator_api_key.get_secret_value()}
            operator_queue = "/api/operator/queue"
            ticket_id = ticket.json()["ticket_id"]
            ticket_history = f"{operator_queue}/{ticket_id}/history"
            accept_url = f"{operator_queue}/{ticket_id}/accept"
            assert (
                await client.get(operator_queue, headers=admin(alpha))
            ).status_code == 401
            assert (
                await client.get(
                    role_url, headers={"X-Admin-Key": alpha_operator["X-Operator-Key"]}
                )
            ).status_code == 401
            assert (
                await client.get(operator_queue, headers=beta_operator)
            ).json() == []
            assert (
                await client.get(ticket_history, headers=beta_operator)
            ).status_code == 404
            assert (
                await client.post(
                    accept_url, headers={**beta_operator, "X-Shop-ID": alpha.id}
                )
            ).status_code == 401
            assert (
                await client.get(ticket_history, headers=alpha_operator)
            ).status_code == 200
            assert (await client.get(operator_queue, headers=alpha_operator)).json()[0][
                "ticket_id"
            ] == ticket_id
            attempts = await asyncio.gather(
                client.post(accept_url, headers=alpha_operator),
                client.post(accept_url, headers=alpha_operator),
            )
            assert sorted(reply.status_code for reply in attempts) == [200, 409]
            assert (
                next(reply for reply in attempts if reply.status_code == 200).json()[
                    "status"
                ]
                == "accepted"
            )
            assert (
                await client.get(operator_queue, headers=alpha_operator)
            ).json() == []
            assert (
                await client.get(ticket_history, headers=alpha_operator)
            ).status_code == 200
            customer_ticket = f"{ticket_url}/{ticket_id}"
            assert (await client.get(customer_ticket, headers=account(alpha))).json()[
                "status"
            ] == "accepted"
            assert (
                await client.get(customer_ticket, headers=account(beta))
            ).status_code == 404

            beta_origin = {"Origin": beta.origins[0]}
            no_handoff = await client.post(
                "/api/chat", headers=beta_origin, json={"message": "Не вызывайте оператора"}
            )
            assert no_handoff.status_code == 200, no_handoff.text
            assert (await client.get(operator_queue, headers=beta_operator)).json() == []
            handoff = await client.post(
                "/api/chat", headers=beta_origin, json={"message": "Позовите оператора"}
            )
            assert handoff.status_code == 200, handoff.text
            operator_tickets = (await client.get(operator_queue, headers=beta_operator)).json()
            assert len(operator_tickets) == 1
            assert operator_tickets[0]["conversation_id"] == handoff.json()["conversation_id"]
            assert (await client.get(operator_queue, headers=alpha_operator)).json() == []

            reset = await client.patch(
                role_url,
                headers=admin(alpha),
                json={"revision": fresh_snapshot["revision"], "text": None},
            )
            assert reset.status_code == 200
            assert reset.json()["text"] == prompt_service.default_prompts().customer
            assert (await client.get(prompts_url, headers=admin(alpha))).json()[
                "profile"
            ] == profile
            assert current_shop.get() is None
