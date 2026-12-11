"""Read-only retrieval from the nopCommerce PostgreSQL catalog."""

from dataclasses import dataclass
from urllib.parse import quote

from app.config import settings

from sqlalchemy import (
    Integer, Text, any_, bindparam, case, cast, column,
    func, or_, select, table, true,
)
from sqlalchemy.dialects.postgresql import ARRAY, REGCONFIG
from sqlalchemy.sql.selectable import TableClause
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.base import RepositoryResult, not_configured


_QUERY_TEXT_LIMIT = 1_000
_QUERY_TERM_LIMIT = 12
_NAME_MATCH_CANDIDATES = 3


def _table(name: str, *names: str) -> TableClause:
    return table(name, *(column(name) for name in names), schema="public")


_product = _table(
    "Product", "Id", "Name", "Sku", "ManufacturerPartNumber", "ShortDescription",
    "FullDescription", "Price", "OldPrice", "CallForPrice", "AvailableForPreOrder",
    "UseMultipleWarehouses", "StockQuantity", "Published", "Deleted", "VisibleIndividually",
)
_manufacturer = _table("Manufacturer", "Id", "Name", "Published", "Deleted")
_manufacturer_link = _table("Product_Manufacturer_Mapping", "ProductId", "ManufacturerId")
_category = _table("Category", "Id", "Name", "Published", "Deleted")
_category_link = _table("Product_Category_Mapping", "ProductId", "CategoryId")
_spec_link = _table(
    "Product_SpecificationAttribute_Mapping", "ProductId", "SpecificationAttributeOptionId",
    "CustomValue", "ShowOnProductPage",
)
_spec_option = _table("SpecificationAttributeOption", "Id", "Name", "SpecificationAttributeId")
_spec = _table("SpecificationAttribute", "Id", "Name")
_inventory = _table("ProductWarehouseInventory", "ProductId", "StockQuantity", "ReservedQuantity")
_slug = _table("UrlRecord", "Id", "EntityId", "EntityName", "LanguageId", "IsActive", "Slug")

_VISIBLE = (_product.c.Published.is_(True), _product.c.Deleted.is_(False), _product.c.VisibleIndividually.is_(True))
_BRANDS = (
    select(func.string_agg(cast(_manufacturer.c.Name, Text).distinct(), ", "))
    .select_from(_manufacturer_link.join(_manufacturer, _manufacturer.c.Id == _manufacturer_link.c.ManufacturerId))
    .where(
        _manufacturer_link.c.ProductId == _product.c.Id,
        _manufacturer.c.Published.is_(True), _manufacturer.c.Deleted.is_(False),
    )
    .correlate(_product)
    .scalar_subquery()
)
_CATEGORIES = (
    select(func.string_agg(cast(_category.c.Name, Text).distinct(), ", "))
    .select_from(_category_link.join(_category, _category.c.Id == _category_link.c.CategoryId))
    .where(
        _category_link.c.ProductId == _product.c.Id,
        _category.c.Published.is_(True), _category.c.Deleted.is_(False),
    )
    .correlate(_product)
    .scalar_subquery()
)
_SPECIFICATIONS = (
    select(func.string_agg((
        cast(_spec.c.Name, Text) + ": " + func.coalesce(
            func.nullif(cast(_spec_link.c.CustomValue, Text), ""), cast(_spec_option.c.Name, Text),
        )
    ).distinct(), "; "))
    .select_from(
        _spec_link.join(_spec_option, _spec_option.c.Id == _spec_link.c.SpecificationAttributeOptionId)
        .join(_spec, _spec.c.Id == _spec_option.c.SpecificationAttributeId)
    )
    .where(_spec_link.c.ProductId == _product.c.Id, _spec_link.c.ShowOnProductPage)
    .correlate(_product)
    .scalar_subquery()
)
_STOCK = (
    select(cast(func.sum(_inventory.c.StockQuantity - _inventory.c.ReservedQuantity), Integer))
    .where(_inventory.c.ProductId == _product.c.Id)
    .correlate(_product)
    .scalar_subquery()
)
_ACTIVE_SLUG = (
    select(cast(_slug.c.Slug, Text))
    .where(_slug.c.EntityName == "Product", _slug.c.EntityId == _product.c.Id, _slug.c.IsActive)
    .order_by((_slug.c.LanguageId == 0).desc(), _slug.c.Id.desc())
    .limit(1)
    .correlate(_product)
    .scalar_subquery()
)
_PRODUCT_FACTS = (
    select(
        _product.c.Id.label("id"), cast(_product.c.Name, Text).label("name"),
        cast(_product.c.Sku, Text).label("sku"),
        cast(_product.c.ManufacturerPartNumber, Text).label("manufacturer_part_number"),
        func.regexp_replace(func.coalesce(cast(_product.c.ShortDescription, Text), ""), "<[^>]+>", " ", "g")
        .label("short_description"),
        _product.c.FullDescription.label("full_description"),
        _product.c.Price.label("price"), _product.c.OldPrice.label("old_price"),
        _product.c.CallForPrice.label("call_for_price"),
        _product.c.AvailableForPreOrder.label("available_for_preorder"),
        case((_product.c.UseMultipleWarehouses, func.coalesce(_STOCK, 0)), else_=_product.c.StockQuantity)
        .label("stock_quantity"),
        func.coalesce(_BRANDS, "").label("manufacturers"),
        func.coalesce(_CATEGORIES, "").label("categories"),
        func.coalesce(_SPECIFICATIONS, "").label("specifications"),
        _ACTIVE_SLUG.label("slug"),
    )
    .where(*_VISIBLE)
    .cte("product_facts")
)
_facts = _PRODUCT_FACTS.c
_RESULT_FIELDS = tuple(field for field in _facts if field.key != "full_description")

_words = func.regexp_split_to_table(
    func.lower(bindparam("query", type_=Text)), "[^[:alnum:]_-]+",
).table_valued(column("term", Text)).render_derived()
_russian = cast("russian", REGCONFIG)
_terms = (
    select(_words.c.term, func.plainto_tsquery(_russian, _words.c.term).label("tsquery"))
    .where(func.length(_words.c.term) >= 2)
    .distinct()
    .limit(_QUERY_TERM_LIMIT)
    .cte("terms")
    .prefix_with("MATERIALIZED")
)
_search_document = (
    select(func.lower(func.concat_ws(
        " ", _facts.name, _facts.sku, _facts.manufacturer_part_number, _facts.manufacturers,
        _facts.categories, _facts.short_description,
        func.regexp_replace(func.coalesce(cast(_facts.full_description, Text), ""), "<[^>]+>", " ", "g"),
        _facts.specifications,
    )).label("value"))
    .correlate(_PRODUCT_FACTS)
    .offset(0)
    .lateral()
)
_score = (
    select(cast(func.count(), Integer).label("relevance"))
    .select_from(_terms)
    .where(or_(
        _search_document.c.value.ilike("%" + _terms.c.term + "%"),
        func.to_tsvector(_russian, _search_document.c.value).bool_op("@@")(_terms.c.tsquery),
    ))
    .correlate(_search_document)
    .lateral()
)
_SEARCH = (
    select(*_RESULT_FIELDS, _score.c.relevance)
    .select_from(_PRODUCT_FACTS.join(_search_document, true()).join(_score, true()))
    .where(_score.c.relevance > 0)
    .order_by(_score.c.relevance.desc(), _facts.name, _facts.id)
    .limit(bindparam("limit", type_=Integer))
)
_identifiers = bindparam("identifiers", type_=ARRAY(Text))
_COMPARE = (
    select(*_RESULT_FIELDS)
    .where(or_(cast(_facts.id, Text) == any_(_identifiers), func.lower(func.coalesce(_facts.sku, "")) == any_(_identifiers)))
    .order_by(_facts.name, _facts.id)
    .limit(bindparam("limit", type_=Integer))
)
_CARDS_BY_SKU = (
    select(cast(_product.c.Name, Text).label("name"), cast(_product.c.Sku, Text).label("sku"),
           _ACTIVE_SLUG.label("slug"))
    .where(*_VISIBLE, func.lower(_product.c.Sku) == func.lower(bindparam("sku", type_=Text)))
    .limit(2)
)
_OVERVIEW = (
    select(_category.c.Name)
    .select_from(
        _category.join(_category_link, _category_link.c.CategoryId == _category.c.Id)
        .join(_product, _product.c.Id == _category_link.c.ProductId)
    )
    .where(_category.c.Published.is_(True), _category.c.Deleted.is_(False), *_VISIBLE)
    .group_by(_category.c.Id, _category.c.Name)
    .order_by(func.count(_product.c.Id.distinct()).desc(), _category.c.Name, _category.c.Id)
    .limit(bindparam("limit", type_=Integer))
)


@dataclass(frozen=True)
class CatalogCard:
    name: str
    sku: str
    url: str | None


class CatalogRepository:
    """Retrieve grounded product facts without allowing model-generated SQL."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        *,
        public_url: str | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._public_url = public_url

    def configure(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None,
    ) -> None:
        self._session_factory = session_factory

    async def overview(self) -> list[str] | None:
        """Return the most populated visible categories."""
        if self._session_factory is None:
            return None
        async with self._session_factory() as session:
            names = await session.scalars(_OVERVIEW, {"limit": settings.catalog_overview_limit})
            return list(names)

    async def cards_by_sku(self, sku: str) -> list[CatalogCard] | None:
        if self._session_factory is None:
            return None
        async with self._session_factory() as session:
            result = await session.execute(_CARDS_BY_SKU, {"sku": sku})
            return [
                CatalogCard(name=row.name, sku=row.sku, url=self._product_url(row.slug))
                for row in result
            ]

    async def search(self, query: str, filters: dict[str, object]) -> RepositoryResult:
        if self._session_factory is None:
            return not_configured("catalog", "search")

        retrieval_query = " ".join(
            part.strip()
            for part in (
                query,
                str(filters.get("object_type") or ""),
                str(filters.get("requirements") or ""),
            )
            if part.strip()
        )
        if not retrieval_query:
            return RepositoryResult(configured=True, data={"query": query, "results": []})

        async with self._session_factory() as session:
            result = await session.execute(
                _SEARCH,
                {"query": retrieval_query[:_QUERY_TEXT_LIMIT], "limit": settings.catalog_search_limit},
            )
        products = [self._product(row) for row in result.mappings().all()]
        return RepositoryResult(
            configured=True,
            data={
                "query": query,
                "results": products,
                "status": "found" if products else "no_matches",
                "source": "postgresql_store_catalog",
            },
        )

    async def compare(
        self,
        product_ids: list[str],
        attributes: list[str],
    ) -> RepositoryResult:
        if self._session_factory is None:
            return not_configured("catalog", "compare")

        limit = settings.catalog_compare_limit
        identifiers = list(
            dict.fromkeys(value.casefold().strip() for value in product_ids if value.strip())
        )[:limit]
        if not identifiers:
            return RepositoryResult(configured=True, data={"products": []})

        async with self._session_factory() as session:
            result = await session.execute(_COMPARE, {"identifiers": identifiers, "limit": limit})
        products = [self._product(row) for row in result.mappings().all()]
        if len(products) < len(identifiers):
            matched: set[str] = {
                str(product[field]).casefold()
                for product in products for field in ("id", "sku")
            }
            async with self._session_factory() as session:
                for identifier in identifiers:
                    if identifier in matched or len(products) >= limit:
                        continue
                    candidates = await session.execute(
                        _SEARCH, {"query": identifier, "limit": _NAME_MATCH_CANDIDATES},
                    )
                    for row in candidates.mappings():
                        if identifier in str(row["name"]).casefold() and all(
                            product["id"] != row["id"] for product in products
                        ):
                            products.append(self._product(row))
                            break
        if attributes:
            requested = tuple(value.casefold().strip() for value in attributes if value.strip())
            for product in products:
                facts = str(product.get("specifications") or "")
                product["requested_specifications"] = [
                    fact.strip()
                    for fact in facts.split(";")
                    if any(term in fact.casefold() for term in requested)
                ]
        return RepositoryResult(
            configured=True,
            data={"products": products, "source": "postgresql_store_catalog"},
        )

    def _product_url(self, slug: object) -> str | None:
        root = (settings.catalog_public_url if self._public_url is None else self._public_url).rstrip("/")
        return f"{root}/{quote(slug, safe='')}" if root and isinstance(slug, str) and slug else None

    def _product(self, row: RowMapping) -> dict[str, object]:
        stock_quantity = row.get("stock_quantity")
        slug: object = row.get("slug")
        return {
            "id": row.get("id"),
            "name": row.get("name"),
            "sku": row.get("sku"),
            "manufacturer_part_number": row.get("manufacturer_part_number"),
            "manufacturers": row.get("manufacturers"),
            "categories": row.get("categories"),
            "short_description": row.get("short_description"),
            "price": str(row["price"]) if row.get("price") is not None else None,
            "old_price": str(row["old_price"]) if row.get("old_price") is not None else None,
            "call_for_price": row.get("call_for_price"),
            "stock_quantity": stock_quantity,
            "in_stock": isinstance(stock_quantity, int) and stock_quantity > 0,
            "available_for_preorder": row.get("available_for_preorder"),
            "specifications": row.get("specifications"),
            "slug": slug,
            "url": self._product_url(slug),
            "relevance": row.get("relevance"),
        }

    async def find_duplicates(self, products: str) -> RepositoryResult:
        return not_configured("catalog", "find_duplicates")

    async def normalize_attributes(self, values: str) -> RepositoryResult:
        return not_configured("catalog", "normalize_attributes")

    async def generate_seo(
        self,
        name: str,
        manufacturer: str,
        attributes: str,
    ) -> RepositoryResult:
        return not_configured("catalog", "generate_seo")
