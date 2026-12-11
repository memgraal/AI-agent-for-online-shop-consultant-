"""Knowledge repository facade for in-memory and PostgreSQL-backed search."""

from collections import OrderedDict
from collections.abc import Sequence
import re

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings
from app.repositories.base import RepositoryResult
from app.repositories.knowledge.persistence import KnowledgePersistenceMixin
from app.repositories.knowledge_terms import explicit_product_code
from app.repositories.knowledge.types import KnowledgeCapacityExceeded, KnowledgeChunk
from app.schemas.commerce.supplier_policy import SUPPLIER_POLICY_DOCUMENT


class KnowledgeRepository(KnowledgePersistenceMixin):
    """Search uploaded passages and reviewed FAQ facts."""

    def __init__(
        self,
        *,
        max_documents: int | None = None,
        max_chunks: int | None = None,
        max_indexed_chars: int | None = None,
        faq_session_factory: async_sessionmaker[AsyncSession] | None = None,
        document_session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self._max_documents = (
            max_documents
            if max_documents is not None
            else settings.knowledge_max_documents
        )
        self._max_chunks = (
            max_chunks if max_chunks is not None else settings.knowledge_max_chunks
        )
        self._max_indexed_chars = (
            max_indexed_chars
            if max_indexed_chars is not None
            else settings.knowledge_max_indexed_chars
        )
        self._documents: OrderedDict[str, list[KnowledgeChunk]] = OrderedDict()
        self._archived_documents: set[str] = set()
        self._document_versions: dict[str, int] = {}
        self._chunk_count = 0
        self._indexed_chars = 0
        self._faq_session_factory = faq_session_factory
        self._document_session_factory = document_session_factory

    def configure_faq(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None,
    ) -> None:
        self._faq_session_factory = session_factory

    def configure_documents(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None,
    ) -> None:
        self._document_session_factory = session_factory

    @property
    def storage_name(self) -> str:
        return (
            "postgresql"
            if self._document_session_factory is not None
            else "process_memory"
        )

    async def add_document(
        self,
        document_id: str,
        title: str,
        text: str,
        *,
        source_url: str = "",
        product_sku: str = "",
        section: str = "",
        page: int | None = None,
    ) -> RepositoryResult:
        if not text.strip():
            return RepositoryResult(
                configured=True, data={"added": 0, "reason": "empty"}
            )
        chunks = self._make_chunks(
            document_id, title, [(page, text)], source_url, product_sku, section
        )
        version = await self._store_document(document_id, title, chunks)
        return RepositoryResult(
            configured=True,
            data={
                "document_id": document_id,
                "chunks_added": len(chunks),
                "version": version,
            },
        )

    async def add_document_pages(
        self,
        document_id: str,
        title: str,
        pages: Sequence[tuple[int, str]],
        *,
        source_url: str = "",
        product_sku: str = "",
        section: str = "",
    ) -> RepositoryResult:
        """Store a document while retaining its extracted page citations."""
        chunks = self._make_chunks(
            document_id, title, pages, source_url, product_sku, section
        )
        if not chunks:
            return RepositoryResult(
                configured=True, data={"added": 0, "reason": "empty"}
            )
        version = await self._store_document(document_id, title, chunks)
        return RepositoryResult(
            configured=True,
            data={
                "document_id": document_id,
                "chunks_added": len(chunks),
                "version": version,
            },
        )

    async def _store_document(
        self, document_id: str, title: str, chunks: list[KnowledgeChunk]
    ) -> int:
        if self._document_session_factory is not None:
            return await self._replace_document_persistent(document_id, title, chunks)
        return self._replace_document(document_id, chunks)

    def _replace_document(self, document_id: str, chunks: list[KnowledgeChunk]) -> int:
        existing = self._documents.get(document_id, [])
        next_document_count = len(self._documents) + (
            0 if document_id in self._documents else 1
        )
        next_chunk_count = self._chunk_count - len(existing) + len(chunks)
        next_indexed_chars = self._indexed_chars - sum(
            len(chunk.text) for chunk in existing
        )
        next_indexed_chars += sum(len(chunk.text) for chunk in chunks)
        if (
            next_document_count > self._max_documents
            or next_chunk_count > self._max_chunks
            or next_indexed_chars > self._max_indexed_chars
        ):
            raise KnowledgeCapacityExceeded(
                "Индекс базы знаний достиг лимита; освободите место или подключите постоянное хранилище."
            )
        self._documents[document_id] = chunks
        self._archived_documents.discard(document_id)
        version = self._document_versions.get(document_id, 0) + 1
        self._document_versions[document_id] = version
        self._chunk_count = next_chunk_count
        self._indexed_chars = next_indexed_chars
        return version

    @staticmethod
    def _make_chunks(
        document_id: str,
        title: str,
        pages: Sequence[tuple[int | None, str]],
        source_url: str,
        product_sku: str,
        section: str,
    ) -> list[KnowledgeChunk]:
        chunks: list[KnowledgeChunk] = []
        for page, text in pages:
            parts = [
                part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()
            ]
            for part in parts:
                while len(part) > 1200:
                    cut = part.rfind(" ", 0, 1200)
                    cut = cut if cut > 400 else 1200
                    chunks.append(
                        KnowledgeChunk(
                            document_id,
                            title,
                            part[:cut],
                            source_url,
                            product_sku,
                            section,
                            page,
                        )
                    )
                    part = part[cut:].strip()
                if part:
                    chunks.append(
                        KnowledgeChunk(
                            document_id,
                            title,
                            part,
                            source_url,
                            product_sku,
                            section,
                            page,
                        )
                    )
        return chunks

    async def list_documents(self) -> RepositoryResult:
        if self._document_session_factory is not None:
            return await self._list_documents_persistent()
        return RepositoryResult(
            configured=True,
            data=[
                {
                    "document_id": document_id,
                    "title": chunks[0].title,
                    "source_url": chunks[0].source_url,
                    "product_sku": chunks[0].product_sku,
                    "chunks": len(chunks),
                    "version": self._document_versions.get(document_id, 1),
                    "is_archived": document_id in self._archived_documents,
                    "is_deleted": False,
                }
                for document_id, chunks in self._documents.items()
            ],
        )

    async def write_supplier_policy(self, body: str) -> int:
        title = "Утверждённые условия поставщика"
        chunk = KnowledgeChunk(SUPPLIER_POLICY_DOCUMENT, title, body, "", "", "", None)
        return await self._store_document(SUPPLIER_POLICY_DOCUMENT, title, [chunk])

    async def read_supplier_policy(self) -> str | None:
        if self._document_session_factory is not None:
            return await self._read_supplier_policy_persistent()
        chunks = self._documents.get(SUPPLIER_POLICY_DOCUMENT)
        if not chunks or SUPPLIER_POLICY_DOCUMENT in self._archived_documents:
            return None
        return chunks[0].text

    async def search(self, query: str, product: str = "") -> RepositoryResult:
        if self._document_session_factory is not None:
            return await self._search_persistent(query, product)
        terms = set(re.findall(r"[\w-]+", query.casefold()))
        product_term = product.casefold().strip()
        fallback_sku = explicit_product_code(query, product_term)
        ranked: list[tuple[float, KnowledgeChunk]] = []
        for document_id, chunks in self._documents.items():
            if document_id == SUPPLIER_POLICY_DOCUMENT or document_id in self._archived_documents:
                continue
            for chunk in chunks:
                product_metadata = f"{chunk.product_sku} {chunk.title}".casefold()
                if product_term and product_term not in product_metadata:
                    continue
                text_terms = set(re.findall(r"[\w-]+", chunk.text.casefold()))
                title_terms = set(re.findall(r"[\w-]+", chunk.title.casefold()))
                score: float = len(terms & text_terms) + 2 * len(terms & title_terms)
                if score == 0 and fallback_sku and fallback_sku == chunk.product_sku.casefold():
                    score = 0.25
                if score:
                    ranked.append((score, chunk))
        ranked.sort(key=lambda item: item[0], reverse=True)
        results = [
            {
                "title": chunk.title,
                "snippet": chunk.text[:700],
                "sku": chunk.product_sku or None,
                "section": chunk.section or None,
                "page": chunk.page,
                "url": chunk.source_url or None,
                "relevance": score,
                "source": "uploaded_document",
            }
            for score, chunk in ranked[:5]
        ]
        results.extend(await self._search_published_faq(query))
        results.sort(key=lambda item: int(item.get("relevance") or 0), reverse=True)
        mode = "uploaded_documents"
        if self._faq_session_factory is not None:
            mode += "+postgresql_published_faq"
        return RepositoryResult(
            configured=True,
            data={"query": query, "results": results[:5], "mode": mode},
        )


knowledge_repository = KnowledgeRepository()
