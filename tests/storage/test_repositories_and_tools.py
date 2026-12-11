import pytest
from decimal import Decimal
from typing import cast

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.analytics import AnalyticsRepository
from app.repositories.catalog import CatalogRepository
from app.repositories.knowledge import KnowledgeCapacityExceeded, KnowledgeRepository
from app.repositories.orders import OrderRepository
from app.services.knowledge.embeddings import cosine_similarity
from app.tools.customer import search_catalog


class _MappingRows:
    def __init__(self, rows):
        self._rows = rows

    def mappings(self):
        return self

    def all(self):
        return self._rows


class _ReadSession:
    def __init__(self, rows):
        self.rows = rows
        self.parameters = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def execute(self, _statement, parameters):
        self.parameters = parameters
        return _MappingRows(self.rows)


class _SessionFactory:
    def __init__(self, session):
        self.session = session

    def __call__(self):
        return self.session


@pytest.mark.parametrize(
    ("repository", "method", "args"),
    [
        (CatalogRepository(), "search", ("alarm", {})),
        (CatalogRepository(), "compare", (["sku-1"], ["power"])),
        (OrderRepository(), "calculate_total", ("items", "person", 1000.0)),
        (AnalyticsRepository(), "summarize_questions", ("month",)),
    ],
)
async def test_async_repository_stubs_return_unconfigured(repository, method, args):
    result = await getattr(repository, method)(*args)

    assert result.configured is False
    assert "не подключён" in result.message


async def test_langchain_async_tool_awaits_async_repository_stub():
    result = await search_catalog.ainvoke({"query": "коттедж"})

    assert "не подключён" in result


async def test_catalog_search_returns_grounded_postgresql_product_facts(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import settings

    monkeypatch.setattr(settings, "catalog_search_limit", 4)
    session = _ReadSession([
        {
            "id": 42,
            "name": "Ajax Hub 2",
            "sku": "AJ-HUB2",
            "manufacturer_part_number": "HUB2-W",
            "manufacturers": "Ajax",
            "categories": "Охранные панели",
            "short_description": "Централь охранной системы",
            "price": Decimal("24990.0000"),
            "old_price": Decimal("26990.0000"),
            "call_for_price": False,
            "stock_quantity": 7,
            "available_for_preorder": False,
            "specifications": "Каналы связи: Ethernet, LTE",
            "slug": "ajax-hub-2",
            "relevance": 2,
        }
    ])
    repository = CatalogRepository(
        cast(async_sessionmaker[AsyncSession], _SessionFactory(session))
    )

    result = await repository.search("Ajax Hub", {})

    assert result.configured is True
    assert isinstance(result.data, dict)
    assert result.data["source"] == "postgresql_store_catalog"
    assert result.data["status"] == "found"
    assert result.data["results"][0]["sku"] == "AJ-HUB2"
    assert result.data["results"][0]["price"] == "24990.0000"
    assert result.data["results"][0]["in_stock"] is True
    assert session.parameters == {"query": "Ajax Hub", "limit": 4}


async def test_empty_catalog_search_reports_connected_source_without_matches():
    repository = CatalogRepository(
        cast(async_sessionmaker[AsyncSession], _SessionFactory(_ReadSession([])))
    )

    result = await repository.search("камеры", {})

    assert result.configured is True
    assert isinstance(result.data, dict)
    assert result.data["status"] == "no_matches"
    assert result.data["source"] == "postgresql_store_catalog"


async def test_empty_knowledge_index_returns_no_results_without_claiming_source_is_missing():
    result = await KnowledgeRepository().search("manual", "sku-1")

    assert result.configured is True
    assert isinstance(result.data, dict)
    assert result.data["results"] == []


async def test_knowledge_search_returns_matching_passage_and_citation_metadata():
    repository = KnowledgeRepository()
    await repository.add_document(
        "manual-1", "Установка датчика", "Подключение питания 12 В постоянного тока.",
        product_sku="SKU-12", section="Питание", page=4,
        source_url="https://example.test/manual",
    )

    result = await repository.search("питания 12 В", "SKU-12")

    assert isinstance(result.data, dict)
    assert len(result.data["results"]) == 1
    citation = result.data["results"][0]
    assert citation["sku"] == "SKU-12"
    assert citation["page"] == 4
    assert citation["section"] == "Питание"
    assert citation["url"] == "https://example.test/manual"


async def test_knowledge_search_product_filter_matches_title_as_well_as_sku():
    repository = KnowledgeRepository()
    await repository.add_document(
        "manual-2", "Домофон VIZIT", "Устройство поддерживает вызов с панели.",
        product_sku="VZ-100",
    )

    result = await repository.search("вызов панели", "Домофон VIZIT")

    assert isinstance(result.data, dict)
    assert len(result.data["results"]) == 1
    assert result.data["results"][0]["title"] == "Домофон VIZIT"


def test_cosine_similarity_handles_matching_and_invalid_vectors():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([1.0], [1.0, 0.0]) == 0.0


async def test_knowledge_search_includes_only_retrieved_published_faq():
    session = _ReadSession([
        {
            "id": 3,
            "category": "гарантия и обслуживание",
            "normalized_question": "Какая гарантия на товар?",
            "answer": "Срок гарантии указан в карточке товара.",
            "relevance": 2,
        }
    ])
    repository = KnowledgeRepository(
        faq_session_factory=cast(
            async_sessionmaker[AsyncSession], _SessionFactory(session)
        )
    )

    result = await repository.search("гарантия на товар")

    assert isinstance(result.data, dict)
    assert result.data["results"][0]["source"] == "reviewed_published_faq"
    assert result.data["results"][0]["snippet"] == "Срок гарантии указан в карточке товара."


async def test_knowledge_index_rejects_capacity_overflow_without_evicting_existing_data():
    repository = KnowledgeRepository(max_documents=1, max_chunks=2, max_indexed_chars=100)
    await repository.add_document("doc-1", "Первый", "Сведения о питании 12 В.")

    with pytest.raises(KnowledgeCapacityExceeded):
        await repository.add_document("doc-2", "Второй", "Другой источник.")

    result = await repository.search("питании 12 В")
    assert isinstance(result.data, dict)
    assert len(result.data["results"]) == 1
    assert result.data["results"][0]["title"] == "Первый"


async def test_public_lookup_cache_expires_and_traces_hit(monkeypatch, caplog) -> None:
    import logging
    from app.repositories.base import RepositoryResult
    from app.tools import observability

    observability.clear_public_tool_cache()
    caplog.set_level(logging.INFO, logger="app.tools")
    now: float = 10
    calls: int = 0
    monkeypatch.setattr(observability, "monotonic", lambda: now)
    monkeypatch.setattr(observability.settings, "tool_cache_ttl_seconds", 2)

    async def lookup() -> RepositoryResult:
        nonlocal calls
        calls += 1
        return RepositoryResult(configured=True, data=str(calls))

    try:
        assert await observability.run_tool("search_catalog", lookup, cache_args=("sku",)) == "1"
        assert await observability.run_tool("search_catalog", lookup, cache_args=("sku",)) == "1"
        spans = [record.span_id for record in caplog.records if record.event == "tool.cache_hit"]
        assert len(spans) == 1 and len(spans[0]) == 16
        now += 2
        assert await observability.run_tool("search_catalog", lookup, cache_args=("sku",)) == "2"
    finally:
        observability.clear_public_tool_cache()


async def test_cache_invalidation_during_lookup_and_failed_source() -> None:
    import asyncio
    from app.repositories.base import RepositoryResult
    from app.tools import observability

    observability.clear_public_tool_cache()
    started: asyncio.Event = asyncio.Event()
    release: asyncio.Event = asyncio.Event()

    async def slow() -> RepositoryResult:
        started.set()
        await release.wait()
        return RepositoryResult(configured=True, data="stale")

    async def unavailable() -> RepositoryResult:
        return RepositoryResult(configured=False, message="unavailable")

    async def fresh() -> RepositoryResult:
        return RepositoryResult(configured=True, data="fresh")

    key = ("manual", "sku")
    pending = asyncio.create_task(observability.run_tool("search_knowledge_base", slow, cache_args=key))
    try:
        await started.wait()
        observability.clear_public_tool_cache()
        release.set()
        assert await pending == "stale"
        assert await observability.run_tool("search_knowledge_base", unavailable, cache_args=key) == "unavailable"
        assert await observability.run_tool("search_knowledge_base", fresh, cache_args=key) == "fresh"
        assert await observability.run_tool("search_knowledge_base", unavailable, cache_args=key) == "fresh"
        assert await observability.run_tool("search_knowledge_base", unavailable, cache_args=("manual", "different")) == "unavailable"
    finally:
        observability.clear_public_tool_cache()


async def test_cache_invalidation_preserves_other_shops(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.repositories.base import RepositoryResult
    from app.tools import observability

    shop_id = ""
    calls = 0
    monkeypatch.setattr(observability, "for_shop", lambda _default, _selector: shop_id)
    observability.clear_public_tool_cache()

    async def lookup() -> RepositoryResult:
        nonlocal calls
        calls += 1
        return RepositoryResult(configured=True, data=f"{shop_id}-{calls}")

    try:
        shop_id = "alpha"
        assert await observability.run_tool("search_knowledge_base", lookup, cache_args=("manual",)) == "alpha-1"
        shop_id = "beta"
        assert await observability.run_tool("search_knowledge_base", lookup, cache_args=("manual",)) == "beta-2"
        shop_id = "alpha"
        observability.clear_public_tool_cache()
        assert await observability.run_tool("search_knowledge_base", lookup, cache_args=("manual",)) == "alpha-3"
        shop_id = "beta"
        assert await observability.run_tool("search_knowledge_base", lookup, cache_args=("manual",)) == "beta-2"
    finally:
        shop_id = ""
        observability.clear_public_tool_cache()


async def test_postgres_catalog_overview_uses_visible_products_and_limits_categories() -> None:
    import os

    from sqlalchemy import text
    from app.storage.database import create_database

    url: str = os.getenv("TEST_POSTGRES_URL", "")
    if not url:
        pytest.skip("Requires a disposable TEST_POSTGRES_URL")
    _, engine = create_database(url)
    try:
        async with engine.connect() as connection:
            for statement in (
                'CREATE TABLE public."Category" ("Id" int, "Name" text, "Published" bool, "Deleted" bool)',
                'CREATE TABLE public."Product" ("Id" int, "Published" bool, "Deleted" bool, "VisibleIndividually" bool)',
                'CREATE TABLE public."Product_Category_Mapping" ("CategoryId" int, "ProductId" int)',
                """INSERT INTO public."Category" VALUES
                    (1,'A',true,false),(2,'B',true,false),(3,'C',true,false),
                    (4,'D',true,false),(5,'E',true,false),(6,'F',true,false),
                    (7,'Hidden',false,false),(8,'No visible products',true,false)""",
                'INSERT INTO public."Product" VALUES (1,true,false,true),(2,true,false,true),(3,true,false,false)',
                'INSERT INTO public."Product_Category_Mapping" SELECT i,1 FROM generate_series(1,7) i',
                'INSERT INTO public."Product_Category_Mapping" VALUES (6,2),(6,2),(8,3)',
            ):
                await connection.execute(text(statement))
            sessions = async_sessionmaker(connection)
            assert await CatalogRepository(sessions).overview() == ["F", "A", "B", "C", "D"]
    finally:
        await engine.dispose()


async def test_archived_in_memory_documents_are_excluded_and_can_be_restored() -> None:
    repository = KnowledgeRepository()
    await repository.add_document("manual", "Камера", "Подключение питания")
    assert await repository.archive_document("manual")
    documents = (await repository.list_documents()).data
    assert isinstance(documents, list)
    assert documents[0]["is_archived"] is True
    archived_search = (await repository.search("питания")).data
    assert isinstance(archived_search, dict)
    assert not archived_search["results"]
    assert await repository.restore_document("manual")
    restored_search = (await repository.search("питания")).data
    assert isinstance(restored_search, dict)
    assert restored_search["results"]
