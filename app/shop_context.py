from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph
    from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

    from app.repositories.analytics import AnalyticsRepository
    from app.repositories.catalog import CatalogRepository
    from app.repositories.knowledge import KnowledgeRepository
    from app.schemas.shops import ShopConfig
    from app.services.runtime.configuration.agent_settings import AgentSettingsStore
    from app.services.runtime.configuration.content_controls import ContentControlsStore
    from app.services.conversation.conversations import ConversationStore
    from app.services.conversation.operator_handoff import InMemoryOperatorQueue
    from app.services.runtime.capacity.rate_limit import PostgresRateLimiter


@dataclass(frozen=True)
class ShopRuntime:
    config: ShopConfig
    agent_database_engine: AsyncEngine
    agent_sessions: async_sessionmaker[AsyncSession]
    catalog: CatalogRepository
    knowledge: KnowledgeRepository
    analytics: AnalyticsRepository
    conversations: ConversationStore
    operator_queue: InMemoryOperatorQueue
    content_controls: ContentControlsStore
    agent_settings: AgentSettingsStore
    rate_limiter: PostgresRateLimiter
    customer_agent: Callable[[], CompiledStateGraph]
    admin_agent: Callable[[], CompiledStateGraph]
    faq_analyzer: Callable[[], CompiledStateGraph]
    clear_agent_caches: Callable[[], None]


current_shop: ContextVar[ShopRuntime | None] = ContextVar("current_shop", default=None)
Resource = TypeVar("Resource")


def for_shop(default: Resource, select: Callable[[ShopRuntime], Resource]) -> Resource:
    shop = current_shop.get()
    return select(shop) if shop is not None else default
