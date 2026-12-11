"""PostgreSQL persistence and semantic search for knowledge documents."""

from collections import OrderedDict
from datetime import datetime, timezone
import asyncio
import hashlib
import json
from math import isfinite
import logging
import re

from sqlalchemy import Text, bindparam, cast, column, func, select, table, text, true
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.engine import Row
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.exc import SQLAlchemyError

from app.config import settings
from app.repositories.base import RepositoryResult
from app.repositories.knowledge_terms import chunk_keys, explicit_product_code, search_terms
from app.repositories.knowledge.types import KnowledgeChunk
from app.schemas.commerce.supplier_policy import SUPPLIER_POLICY_DOCUMENT
from app.services.knowledge.embeddings import embed_texts
from app.services.logging import log_event
from app.storage.database import KnowledgeChunkRecord, KnowledgeDocumentRecord
from app.storage.database import KnowledgeDocumentVersionRecord

logger = logging.getLogger("app.repositories")

_faq = table(
    "faq_candidates",
    *(column(name) for name in (
        "id", "category", "normalized_question", "answer", "frequency", "is_published",
    )),
)
_faq_text = (
    select(func.lower(cast(_faq.c.normalized_question, Text) + " " + _faq.c.answer).label("document"))
    .correlate(_faq)
    .offset(0)
    .lateral()
)
_faq_terms = func.unnest(bindparam("terms", type_=ARRAY(Text))).table_valued(column("term", Text)).render_derived()
_faq_score = (
    select(func.count().label("relevance"))
    .select_from(_faq_terms)
    .where(func.strpos(_faq_text.c.document, _faq_terms.c.term) > 0)
    .correlate(_faq_text)
    .lateral()
)
_FAQ_SEARCH = (
    select(_faq.c.id, _faq.c.category, _faq.c.normalized_question, _faq.c.answer, _faq_score.c.relevance)
    .select_from(_faq.join(_faq_text, true()).join(_faq_score, true()))
    .where(_faq.c.is_published.is_(True), _faq.c.answer != "", _faq_score.c.relevance > 0)
    .order_by(_faq_score.c.relevance.desc(), _faq.c.frequency.desc(), _faq.c.id)
    .limit(5)
)


_DOCUMENT_SEARCH_SQL = """
    WITH active AS NOT MATERIALIZED (
        SELECT d.title, d.source_url, d.product_sku, d.section,
               c.text, c.page, c.id, c.search_keys, c.embedding_vec, c.embedding_model
        FROM ai_knowledge_chunks c
        JOIN ai_knowledge_documents d ON d.document_id = c.document_id
        JOIN ai_knowledge_document_versions v ON v.id = c.version_id
        WHERE v.version = d.active_version AND NOT d.is_archived AND d.deleted_at IS NULL
          AND d.document_id <> :supplier_policy_id
          AND (c.search_product IS NULL OR strpos(c.search_product, :product) > 0)
    ), nearest AS MATERIALIZED (
        {nearest}
    ), candidates AS (
        SELECT id FROM active WHERE search_keys && CAST(:keys AS text[])
        UNION
        SELECT id FROM active WHERE :fallback_sku <> '' AND lower(product_sku) = :fallback_sku
          AND search_keys IS NOT NULL
        UNION
        SELECT id FROM nearest
    ), indexed AS (
        SELECT title, source_url, product_sku, section, left(text, 700) AS snippet,
               page, a.id, greatest(coalesce(score.words, 0) + {similarity} * 5,
                                    CASE WHEN :fallback_sku <> '' AND lower(a.product_sku) = :fallback_sku
                                         THEN 0.25 ELSE 0 END) AS relevance
        FROM candidates JOIN active a USING (id)
        CROSS JOIN LATERAL (
            SELECT sum((term = ANY(search_keys))::int
                       + 2 * (('#' || term) = ANY(search_keys))::int) AS words
            FROM unnest(CAST(:terms AS text[])) AS term
        ) score
        ORDER BY relevance DESC, a.id LIMIT 5
    )
    SELECT *, NULL::double precision AS similarity FROM indexed WHERE relevance > 0
    UNION ALL
    SELECT title, source_url, product_sku, section, text AS snippet, page, id,
           NULL AS relevance, {similarity} AS similarity
    FROM active WHERE search_keys IS NULL
"""

_COMPATIBLE_MODEL = "(embedding_model IS NULL OR embedding_model = :model)"
_QUERY_VECTOR = "CAST(CAST(:query_vector AS text) AS vector)"
_SIMILARITY = (
    f"CASE WHEN {_COMPATIBLE_MODEL} AND vector_dims(embedding_vec) = :dimensions "
    f"THEN 1 - (embedding_vec <=> {_QUERY_VECTOR}) ELSE 0 END"
)


def _nearest_sql(indexed: bool) -> str:
    column: str = "embedding_vec::vector(384)" if indexed else "embedding_vec"
    dimensions: str = "384" if indexed else ":dimensions"
    return f"""
        SELECT id FROM active WHERE search_keys IS NOT NULL AND {_COMPATIBLE_MODEL}
          AND vector_dims(embedding_vec) = {dimensions}
        ORDER BY {column} <=> {_QUERY_VECTOR} LIMIT 64
    """


class KnowledgePersistenceMixin:
    """Persistence operations mixed into the lightweight repository facade."""

    _faq_session_factory: async_sessionmaker[AsyncSession] | None
    _document_session_factory: async_sessionmaker[AsyncSession] | None
    _documents: OrderedDict[str, list[KnowledgeChunk]]
    _archived_documents: set[str]
    _document_versions: dict[str, int]
    _chunk_count: int
    _indexed_chars: int

    async def _replace_document_persistent(
        self,
        document_id: str,
        title: str,
        chunks: list[KnowledgeChunk],
    ) -> int:
        session_factory = self._document_session_factory
        if session_factory is None:
            raise RuntimeError("Persistent knowledge storage is not configured.")
        source_url = chunks[0].source_url if chunks else ""
        product_sku = chunks[0].product_sku if chunks else ""
        section = chunks[0].section if chunks else ""
        embeddings: list[list[float]] = []
        if document_id != SUPPLIER_POLICY_DOCUMENT and settings.knowledge_semantic_search:
            try:
                embeddings = await asyncio.to_thread(
                    embed_texts,
                    settings.knowledge_embedding_model,
                    [chunk.text for chunk in chunks],
                )
            except Exception as exc:
                logger.warning("knowledge.embedding_unavailable", exc_info=exc)
        async with session_factory() as session:
            async with session.begin():
                await session.execute(
                    text("SELECT pg_advisory_xact_lock(hashtextextended(:document_id, 0))"),
                    {"document_id": document_id},
                )
                existing = await session.get(KnowledgeDocumentRecord, document_id)
                if existing is None:
                    existing = KnowledgeDocumentRecord(
                        document_id=document_id,
                        title=title,
                        source_url=source_url,
                        product_sku=product_sku,
                        section=section,
                    )
                    session.add(existing)
                    await session.flush()
                else:
                    existing.title = title
                    existing.source_url = source_url
                    existing.product_sku = product_sku
                    existing.section = section
                    existing.is_archived = False
                    existing.archived_at = None
                    existing.deleted_at = None
                current_version = await session.scalar(
                    select(
                        func.coalesce(
                            func.max(KnowledgeDocumentVersionRecord.version), 0
                        )
                    ).where(KnowledgeDocumentVersionRecord.document_id == document_id)
                )
                version = int(current_version or 0) + 1
                version_record = KnowledgeDocumentVersionRecord(
                    document_id=document_id,
                    version=version,
                    title=title,
                    source_url=source_url,
                    product_sku=product_sku,
                    section=section,
                    content_hash=hashlib.sha256(
                        "\n".join(chunk.text for chunk in chunks).encode("utf-8")
                    ).hexdigest(),
                    embedding_model=(
                        settings.knowledge_embedding_model if embeddings else None
                    ),
                )
                session.add(version_record)
                await session.flush()
                existing.active_version = version
                session.add_all(
                    [
                        KnowledgeChunkRecord(
                            document_id=chunk.document_id,
                            version_id=version_record.id,
                            text=chunk.text,
                            search_keys=(chunk_keys(title, chunk.text)
                                         if document_id != SUPPLIER_POLICY_DOCUMENT else None),
                            search_product=f"{product_sku} {title}".casefold(),
                            page=chunk.page,
                            embedding=embeddings[index]
                            if index < len(embeddings)
                            else None,
                            embedding_model=(
                                settings.knowledge_embedding_model
                                if embeddings
                                else None
                            ),
                        )
                        for index, chunk in enumerate(chunks)
                    ]
                )
                return version

    async def _read_supplier_policy_persistent(self) -> str | None:
        factory = self._document_session_factory
        if factory is None:
            return None
        async with factory() as session:
            result = await session.scalars(
                select(KnowledgeChunkRecord.text)
                .join(KnowledgeDocumentVersionRecord, KnowledgeChunkRecord.version_id == KnowledgeDocumentVersionRecord.id)
                .join(KnowledgeDocumentRecord, KnowledgeDocumentVersionRecord.document_id == KnowledgeDocumentRecord.document_id)
                .where(
                    KnowledgeDocumentRecord.document_id == SUPPLIER_POLICY_DOCUMENT,
                    KnowledgeDocumentRecord.active_version == KnowledgeDocumentVersionRecord.version,
                    KnowledgeDocumentRecord.is_archived.is_(False),
                    KnowledgeDocumentRecord.deleted_at.is_(None),
                )
            )
            return result.one_or_none()

    async def _list_documents_persistent(self) -> RepositoryResult:
        session_factory = self._document_session_factory
        if session_factory is None:
            raise RuntimeError("Persistent knowledge storage is not configured.")
        async with session_factory() as session:
            result = await session.execute(
                select(
                    KnowledgeDocumentRecord.document_id,
                    KnowledgeDocumentRecord.title,
                    KnowledgeDocumentRecord.source_url,
                    KnowledgeDocumentRecord.product_sku,
                    func.count(KnowledgeChunkRecord.id).label("chunks"),
                    KnowledgeDocumentRecord.active_version,
                    KnowledgeDocumentRecord.is_archived,
                    KnowledgeDocumentRecord.deleted_at,
                )
                .outerjoin(
                    KnowledgeChunkRecord,
                    (
                        KnowledgeChunkRecord.document_id
                        == KnowledgeDocumentRecord.document_id
                    )
                    & KnowledgeChunkRecord.version_id.in_(
                        select(KnowledgeDocumentVersionRecord.id).where(
                            KnowledgeDocumentVersionRecord.document_id
                            == KnowledgeDocumentRecord.document_id,
                            KnowledgeDocumentVersionRecord.version
                            == KnowledgeDocumentRecord.active_version,
                        )
                    ),
                )
                .where(KnowledgeDocumentRecord.deleted_at.is_(None))
                .group_by(
                    KnowledgeDocumentRecord.document_id,
                    KnowledgeDocumentRecord.title,
                    KnowledgeDocumentRecord.source_url,
                    KnowledgeDocumentRecord.product_sku,
                    KnowledgeDocumentRecord.active_version,
                    KnowledgeDocumentRecord.is_archived,
                    KnowledgeDocumentRecord.deleted_at,
                )
                .order_by(KnowledgeDocumentRecord.document_id)
            )
        return RepositoryResult(
            configured=True,
            data=[
                {
                    "document_id": row.document_id,
                    "title": row.title,
                    "source_url": row.source_url,
                    "product_sku": row.product_sku,
                    "chunks": row.chunks,
                    "version": row.active_version,
                    "is_archived": row.is_archived,
                    "is_deleted": row.deleted_at is not None,
                }
                for row in result
            ],
        )

    async def _search_persistent(self, query: str, product: str) -> RepositoryResult:
        session_factory = self._document_session_factory
        if session_factory is None:
            raise RuntimeError("Persistent knowledge storage is not configured.")
        terms = set(re.findall(r"[\w-]+", query.casefold()))
        product_term = product.casefold().strip()
        fallback_sku = explicit_product_code(query, product_term)
        query_embedding: list[float] | None = None
        if settings.knowledge_semantic_search:
            try:
                query_embedding = (
                    await asyncio.to_thread(
                        embed_texts, settings.knowledge_embedding_model, [query]
                    )
                )[0]
            except Exception as exc:
                logger.warning("knowledge.query_embedding_unavailable", exc_info=exc)
        async with session_factory() as session:
            ranked: list[tuple[float, Row[tuple[object, ...]]]] = []
            keys: list[str] = search_terms(query)
            match_keys: list[str] = keys + ["#" + key for key in keys]
            dimensions: int = len(query_embedding) if query_embedding else 0
            semantic: bool = bool(
                query_embedding and any(query_embedding) and dimensions <= 16000
                and all(isfinite(value) for value in query_embedding)
            )
            indexed: bool = False
            if semantic:
                large_corpus: bool = bool(await session.scalar(text(
                    "SELECT reltuples >= 10000, set_config('plan_cache_mode', 'force_custom_plan', true), "
                    "set_config('hnsw.iterative_scan', 'strict_order', true), "
                    "set_config('hnsw.ef_search', '800', true) "
                    "FROM pg_class WHERE oid = 'ai_knowledge_chunks'::regclass"
                )))
                indexed = dimensions == 384 and large_corpus and not product_term
            statement = text(_DOCUMENT_SEARCH_SQL.format(
                nearest=_nearest_sql(indexed) if semantic else "SELECT id FROM active WHERE false",
                similarity=_SIMILARITY if semantic else "0::double precision",
            ))
            result = await session.stream(
                statement.execution_options(yield_per=128),
                {
                    "terms": keys, "keys": match_keys, "product": product_term,
                    "fallback_sku": fallback_sku,
                    "query_vector": json.dumps(query_embedding) if semantic else None,
                    "dimensions": dimensions, "model": settings.knowledge_embedding_model,
                    "supplier_policy_id": SUPPLIER_POLICY_DOCUMENT,
                },
            )
            async for row in result:
                if row.relevance is not None:
                    score = float(row.relevance)
                else:
                    product_metadata = f"{row.product_sku} {row.title}".casefold()
                    if product_term and product_term not in product_metadata:
                        continue
                    text_terms = set(re.findall(r"[\w-]+", row.snippet.casefold()))
                    title_terms = set(re.findall(r"[\w-]+", row.title.casefold()))
                    keyword_score = len(terms & text_terms) + 2 * len(terms & title_terms)
                    semantic_score = float(row.similarity)
                    score = float(keyword_score) + semantic_score * 5
                    if fallback_sku and fallback_sku == row.product_sku.casefold():
                        score = max(score, 0.25)
                if score > 0:
                    ranked.append((score, row))
                    ranked.sort(key=lambda item: (-item[0], item[1].id))
                    del ranked[5:]
        results = [
            {
                "title": row.title,
                "snippet": row.snippet[:700],
                "sku": row.product_sku or None,
                "section": row.section or None,
                "page": row.page,
                "url": row.source_url or None,
                "relevance": round(score, 4),
                "source": "uploaded_document",
            }
            for score, row in ranked[:5]
        ]
        results.extend(await self._search_published_faq(query))
        results.sort(key=lambda item: float(item.get("relevance") or 0), reverse=True)
        mode = "postgresql_documents"
        if self._faq_session_factory is not None:
            mode += "+postgresql_published_faq"
        return RepositoryResult(
            configured=True,
            data={
                "query": query,
                "results": results[:5],
                "mode": mode + "+semantic" if semantic else mode,
            },
        )

    async def archive_document(self, document_id: str) -> bool:
        return await self._set_document_state(document_id, archived=True)

    async def restore_document(self, document_id: str) -> bool:
        return await self._set_document_state(document_id, archived=False)

    async def delete_document(self, document_id: str) -> bool:
        if self._document_session_factory is None:
            chunks = self._documents.pop(document_id, None)
            if chunks is None:
                return False
            self._archived_documents.discard(document_id)
            self._document_versions.pop(document_id, None)
            self._chunk_count -= len(chunks)
            self._indexed_chars -= sum(len(chunk.text) for chunk in chunks)
            return True
        async with self._document_session_factory() as session:
            async with session.begin():
                document = await session.get(KnowledgeDocumentRecord, document_id)
                if document is None or document.deleted_at is not None:
                    return False
                document.deleted_at = datetime.now(timezone.utc)
                document.is_archived = True
                document.archived_at = document.deleted_at
                return True

    async def list_document_versions(self, document_id: str) -> RepositoryResult:
        if self._document_session_factory is None:
            return RepositoryResult(configured=True, data=[])
        async with self._document_session_factory() as session:
            result = await session.execute(
                select(KnowledgeDocumentVersionRecord)
                .where(KnowledgeDocumentVersionRecord.document_id == document_id)
                .order_by(KnowledgeDocumentVersionRecord.version.desc())
            )
        return RepositoryResult(
            configured=True,
            data=[
                {
                    "version": row.version,
                    "title": row.title,
                    "source_url": row.source_url,
                    "product_sku": row.product_sku,
                    "section": row.section,
                    "content_hash": row.content_hash,
                    "created_at": row.created_at,
                }
                for row in result.scalars()
            ],
        )

    async def _set_document_state(self, document_id: str, *, archived: bool) -> bool:
        if self._document_session_factory is None:
            if document_id not in self._documents:
                return False
            if archived:
                self._archived_documents.add(document_id)
            else:
                self._archived_documents.discard(document_id)
            return True
        async with self._document_session_factory() as session:
            async with session.begin():
                document = await session.get(KnowledgeDocumentRecord, document_id)
                if document is None or document.deleted_at is not None:
                    return False
                document.is_archived = archived
                document.archived_at = datetime.now(timezone.utc) if archived else None
                return True

    async def _search_published_faq(self, query: str) -> list[dict[str, object]]:
        if self._faq_session_factory is None or not query.strip():
            return []
        terms: list[str] = list(dict.fromkeys(
            word for word in re.findall(r"[\w-]+", query[:1000].lower()) if len(word) >= 2
        ))[:12]
        if not terms:
            return []
        try:
            async with self._faq_session_factory() as session:
                result = await session.execute(
                    _FAQ_SEARCH, {"terms": terms}
                )
            return [
                {
                    "title": row["normalized_question"],
                    "snippet": row["answer"],
                    "section": row["category"],
                    "relevance": row["relevance"],
                    "source": "reviewed_published_faq",
                    "source_id": row["id"],
                }
                for row in result.mappings().all()
            ]
        except SQLAlchemyError as exc:
            log_event(
                logger,
                logging.WARNING,
                "repository.faq_search_unavailable",
                error_type=type(exc).__name__,
            )
            return []
