from typing import Annotated, Literal

from langgraph.prebuilt import InjectedState
from langchain_core.tools import tool

from app.shop_context import for_shop
from app.repositories.catalog import CatalogRepository
from app.repositories.knowledge import knowledge_repository
from app.schemas.conversation.operator import OperatorRequest
from app.services.conversation.operator_handoff import operator_handoff_queue
from app.tools.observability import run_tool
from app.services.logging import log_event
import logging

catalog = CatalogRepository()


@tool(response_format="content_and_artifact")
async def search_catalog(query: str, object_type: str = "", area_m2: float | None = None,
                         requirements: str = "",
                         output: Annotated[
                             Literal["analysis", "cards"],
                             "Выбери cards, если покупателю нужны только карточки с названиями, артикулами и ссылками.",
                         ] = "analysis") -> tuple[str, str]:
    """Подобрать товары каталога под задачу и параметры объекта."""
    result = await run_tool("search_catalog", lambda: for_shop(catalog, lambda shop: shop.catalog).search(query, {
        "object_type": object_type, "area_m2": area_m2, "requirements": requirements,
    }), cache_args=(query, object_type, str(area_m2), requirements))
    return result, output


@tool
async def compare_products(product_ids_or_skus: list[str], attributes: list[str]) -> str:
    """Сравнить указанные товары по характеристикам их карточек."""
    return await run_tool("compare_products", lambda: for_shop(catalog, lambda shop: shop.catalog).compare(product_ids_or_skus, attributes))


@tool
async def search_knowledge_base(query: str, product_or_sku: str = "") -> str:
    """Найти информацию в документах и базе знаний магазина."""
    expanded_query = f"{query} {product_or_sku}".strip() if product_or_sku else query
    return await run_tool("search_knowledge_base", lambda: for_shop(knowledge_repository, lambda shop: shop.knowledge).search(expanded_query, product_or_sku),
                          cache_args=(query, product_or_sku))


@tool
async def call_operator(
    reason: str,
    conversation_id: Annotated[str | None, InjectedState("conversation_id")],
    conversation_scope: Annotated[str, InjectedState("conversation_scope")] = "customer",
) -> str:
    """Создать локальную заявку оператору; внешний сервис пока не подключён."""
    if not conversation_id:
        raise ValueError("Для заявки требуется ID текущего диалога.")
    ticket = await for_shop(operator_handoff_queue, lambda shop: shop.operator_queue).create(
        OperatorRequest(reason=reason, conversation_id=conversation_id),
        guest=not conversation_scope.startswith("customer:"),
    )
    log_event(logging.getLogger("app.tools"), logging.INFO,
              "tool.completed", tool="call_operator", status=ticket.status)
    return ticket.model_dump_json()


@tool
async def create_installation_brief(
    object_type: str,
    area_m2: float | None = None,
    rooms_or_zones: list[str] | None = None,
    security_goals: str = "",
    communication_channels: list[str] | None = None,
    backup_autonomy_hours: float | None = None,
    constraints: str = "",
) -> str:
    """Собрать вводные в краткое ТЗ для консультации или передачи монтажнику."""
    from app.services.conversation.project_brief import render_installation_brief

    log_event(logging.getLogger("app.tools"), logging.INFO,
              "tool.started", tool="create_installation_brief")
    brief = render_installation_brief(
        object_type=object_type,
        area_m2=area_m2,
        rooms_or_zones=rooms_or_zones or [],
        security_goals=security_goals,
        communication_channels=communication_channels or [],
        backup_autonomy_hours=backup_autonomy_hours,
        constraints=constraints,
    )
    log_event(logging.getLogger("app.tools"), logging.INFO,
              "tool.completed", tool="create_installation_brief",
              answer_chars=len(brief))
    return brief


CUSTOMER_TOOLS = [search_catalog, compare_products, search_knowledge_base,
                  call_operator, create_installation_brief]
