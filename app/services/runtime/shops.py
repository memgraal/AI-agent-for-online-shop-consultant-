import asyncio
import logging
from collections.abc import Callable, Sequence
from contextlib import AsyncExitStack
from functools import lru_cache
from hashlib import sha256
from typing import Literal

from langgraph.graph.state import CompiledStateGraph
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.agents.admin import build_admin_agent
from app.agents.customer import build_customer_agent
from app.agents.faq_analyzer import build_faq_analyzer
from app.config import settings
from app.repositories.analytics import AnalyticsRepository
from app.repositories.catalog import CatalogRepository
from app.repositories.knowledge import KnowledgeRepository
from app.schemas.shops import DatabaseAddress, ShopConfig, database_address
from app.services.runtime.configuration.agent_settings import AgentSettingsStore
from app.services.runtime.configuration.content_controls import ContentControlsStore
from app.services.conversation.conversations import ConversationStore
from app.services.logging import log_event
from app.services.conversation.operator_handoff import InMemoryOperatorQueue
from app.services.runtime.capacity.rate_limit import PostgresRateLimiter
from app.shop_context import ShopRuntime
from app.storage.database import create_database, create_database_probe, initialize_database


logger = logging.getLogger("app.shops")

GraphFactory = Callable[[], CompiledStateGraph]
ShopAccess = Literal["admin", "storefront", "operator"]


class Shops:
    """Owns the stores, connection pools and agent graphs for each configured shop."""

    def __init__(self, configs: Sequence[ShopConfig]) -> None:
        self.configs = {config.id: config for config in configs}
        self.origins = {
            origin: config.id for config in configs for origin in config.origins
        }
        self.runtimes: dict[str, ShopRuntime] = {}
        self.healthy: set[str] = set()
        self._validate(configs)
        self._keys: dict[ShopAccess, dict[bytes, str]] = {
            "admin": {},
            "storefront": {},
            "operator": {},
        }
        for config in configs:
            for access, key in self._credentials(config):
                if key is not None:
                    self._keys[access][
                        sha256(key.get_secret_value().encode()).digest()
                    ] = config.id

    @staticmethod
    def _credentials(
        config: ShopConfig,
    ) -> tuple[tuple[ShopAccess, SecretStr | None], ...]:
        return (
            ("admin", config.admin_api_key),
            ("storefront", config.storefront_api_key),
            ("operator", config.operator_api_key),
        )

    def authenticated_shop(self, key: str, *, access: ShopAccess) -> str | None:
        return self._keys[access].get(sha256(key.encode()).digest())

    def _validate(self, configs: Sequence[ShopConfig]) -> None:
        if len(self.configs) != len(configs):
            raise RuntimeError("Shop IDs must be unique.")
        if len(self.origins) != sum(len(config.origins) for config in configs):
            raise RuntimeError("Origins must belong to exactly one shop.")
        keys: set[str] = set()
        databases: set[DatabaseAddress] = set()
        for config in configs:
            for _, key in self._credentials(config):
                if key is not None:
                    value = key.get_secret_value()
                    if value in keys:
                        raise RuntimeError(
                            "Use distinct admin, storefront and operator keys for each shop."
                        )
                    keys.add(value)
            for dsn in (
                config.agent_database_url,
                config.store_database_url,
                config.faq_database_url,
            ):
                if dsn is not None:
                    address = database_address(dsn)
                    if address in databases:
                        raise RuntimeError(
                            "Configure a separate database for each shop and purpose."
                        )
                    databases.add(address)

    async def open(self, resources: AsyncExitStack) -> None:
        resources.callback(self.healthy.clear)
        resources.callback(self.runtimes.clear)
        tasks = [asyncio.create_task(self._supervise(config)) for config in self.configs.values()]

        async def stop() -> None:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        resources.push_async_callback(stop)
        if tasks:
            deadline = asyncio.get_running_loop().time() + settings.shop_startup_wait_seconds
            while len(self.runtimes) < len(tasks) and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.05)

    async def _supervise(self, config: ShopConfig) -> None:
        delay = settings.shop_health_interval_seconds
        async with AsyncExitStack() as resources:
            while True:
                try:
                    async with AsyncExitStack() as attempt:
                        runtime = await self._open_shop(attempt, config)
                        await resources.enter_async_context(attempt.pop_all())
                    break
                except Exception as exc:
                    log_event(logger, logging.WARNING, "shop.initialization_failed",
                              shop_id=config.id, error_type=type(exc).__name__)
                    await asyncio.sleep(delay)
            self.runtimes[config.id] = runtime
            self.healthy.add(config.id)
            while True:
                await asyncio.sleep(delay)
                try:
                    async with asyncio.timeout(min(delay, 2)):
                        async with runtime.agent_database_engine.connect() as connection:
                            await connection.execute(text("SELECT 1"))
                except Exception as exc:
                    if config.id in self.healthy:
                        log_event(logger, logging.WARNING, "shop.database_unavailable",
                                  shop_id=config.id, error_type=type(exc).__name__)
                    self.healthy.discard(config.id)
                else:
                    if config.id not in self.healthy:
                        log_event(logger, logging.INFO, "shop.database_recovered", shop_id=config.id)
                    self.healthy.add(config.id)

    async def _open_shop(self, resources: AsyncExitStack, config: ShopConfig) -> ShopRuntime:
        def connect(
            url: SecretStr,
            *,
            read_only: bool = False,
        ) -> tuple[async_sessionmaker[AsyncSession], AsyncEngine]:
            sessions, engine = create_database(
                url.get_secret_value(), read_only=read_only
            )
            resources.push_async_callback(engine.dispose)
            return sessions, engine

        agent_sessions, agent_engine = connect(config.agent_database_url)
        turn_sessions, _ = connect(config.agent_database_url)
        await initialize_database(
            agent_engine, config.agent_database_url.get_secret_value()
        )
        probe = create_database_probe(config.agent_database_url.get_secret_value())
        resources.push_async_callback(probe.dispose)
        catalog_sessions = (
            connect(config.store_database_url, read_only=True)[0]
            if config.store_database_url
            else None
        )
        faq_sessions = (
            connect(config.faq_database_url, read_only=True)[0]
            if config.faq_database_url
            else None
        )
        controls = ContentControlsStore()
        agent_settings = AgentSettingsStore(
            fixed_transport=(settings.llm_provider, settings.llm_base_url)
        )
        await controls.initialize(agent_sessions)
        await agent_settings.initialize(agent_sessions)
        conversations = ConversationStore()
        conversations.configure(agent_sessions, turn_sessions)
        conversations.schedule_retention(resources)
        customer, admin, faq, clear = self._graphs()
        return ShopRuntime(
            config=config,
            agent_database_engine=probe,
            agent_sessions=agent_sessions,
            catalog=CatalogRepository(
                catalog_sessions, public_url=config.catalog_public_url
            ),
            knowledge=KnowledgeRepository(
                faq_session_factory=faq_sessions,
                document_session_factory=agent_sessions,
            ),
            analytics=AnalyticsRepository(agent_sessions),
            conversations=conversations,
            operator_queue=InMemoryOperatorQueue(
                session_factory=agent_sessions,
                operator_enabled=config.operator_api_key is not None,
            ),
            content_controls=controls,
            agent_settings=agent_settings,
            rate_limiter=PostgresRateLimiter(agent_sessions),
            customer_agent=customer,
            admin_agent=admin,
            faq_analyzer=faq,
            clear_agent_caches=clear,
        )

    @staticmethod
    def _graphs() -> tuple[
        GraphFactory, GraphFactory, GraphFactory, Callable[[], None]
    ]:
        customer = lru_cache(maxsize=1)(build_customer_agent)
        admin = lru_cache(maxsize=1)(build_admin_agent)
        faq = lru_cache(maxsize=1)(build_faq_analyzer)

        def clear() -> None:
            customer.cache_clear()
            admin.cache_clear()
            faq.cache_clear()

        return customer, admin, faq, clear
