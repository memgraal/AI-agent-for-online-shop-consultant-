import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from fastapi import HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.repositories.knowledge import KnowledgeCapacityExceeded, KnowledgeRepository
from app.schemas.content.knowledge import (
    KnowledgeDocumentInput,
    KnowledgeDocumentStored,
    KnowledgeUrlInput,
)
from app.schemas.commerce.supplier_policy import SUPPLIER_POLICY_DOCUMENT
from app.services.knowledge.documents.ingestion import (
    DocumentTooLarge,
    InvalidDocument,
    UnsupportedDocumentType,
    extract_document_pages,
)
from app.services.knowledge.documents.download import download_knowledge
from app.tools.observability import clear_public_tool_cache


@dataclass(frozen=True, kw_only=True)
class KnowledgeFileSource:
    document_id: str
    title: str
    source_url: str
    product_sku: str
    section: str


def _require_regular_document(document_id: str) -> None:
    if document_id.strip() == SUPPLIER_POLICY_DOCUMENT:
        raise HTTPException(status_code=422, detail="Условия поставщика публикуются через отдельную ручку.")


@contextmanager
def _document_errors() -> Iterator[None]:
    try:
        yield
    except UnsupportedDocumentType as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except DocumentTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except InvalidDocument as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except KnowledgeCapacityExceeded as exc:
        raise HTTPException(
            status_code=503, detail=str(exc), headers={"Retry-After": "60"}
        ) from exc


async def store_knowledge_text(
    repository: KnowledgeRepository,
    document: KnowledgeDocumentInput,
) -> KnowledgeDocumentStored:
    _require_regular_document(document.document_id)
    with _document_errors():
        result = await repository.add_document(
            document.document_id,
            document.title,
            document.text,
            source_url=document.source_url,
            product_sku=document.product_sku,
            section=document.section,
            page=document.page,
        )
    if not isinstance(result.data, dict):
        raise HTTPException(
            status_code=502, detail="Хранилище знаний вернуло некорректный результат."
        )
    clear_public_tool_cache()
    payload = dict(result.data)
    if repository.storage_name != "process_memory":
        payload["storage"] = repository.storage_name
    return KnowledgeDocumentStored.model_validate(payload)


async def _store_file(
    repository: KnowledgeRepository,
    source: KnowledgeFileSource,
    filename: str,
    content: bytes,
) -> KnowledgeDocumentStored:
    _require_regular_document(source.document_id)
    if len(content) > settings.knowledge_max_upload_bytes:
        raise DocumentTooLarge("Размер файла превышает лимит загрузки.")
    pages = await run_in_threadpool(extract_document_pages, filename, content)
    numbered_pages = [(page, text) for page, text in pages if page is not None]
    if numbered_pages:
        result = await repository.add_document_pages(
            source.document_id,
            source.title,
            numbered_pages,
            source_url=source.source_url,
            product_sku=source.product_sku,
            section=source.section,
        )
    else:
        result = await repository.add_document(
            source.document_id,
            source.title,
            "\n\n".join(text for _, text in pages),
            source_url=source.source_url,
            product_sku=source.product_sku,
            section=source.section,
        )
    if not isinstance(result.data, dict):
        raise RuntimeError("Knowledge repository returned an invalid result.")
    clear_public_tool_cache()
    return KnowledgeDocumentStored.model_validate(
        {**result.data, "storage": repository.storage_name}
    )


async def store_knowledge_upload(
    repository: KnowledgeRepository,
    source: KnowledgeFileSource,
    file: UploadFile,
) -> KnowledgeDocumentStored:
    try:
        with _document_errors():
            content = await file.read(settings.knowledge_max_upload_bytes + 1)
            return await _store_file(repository, source, file.filename or "", content)
    finally:
        await file.close()


async def store_knowledge_url(
    repository: KnowledgeRepository,
    document: KnowledgeUrlInput,
) -> KnowledgeDocumentStored:
    _require_regular_document(document.document_id)
    with _document_errors():
        try:
            filename, content = await asyncio.wait_for(
                asyncio.to_thread(download_knowledge, document.url),
                timeout=settings.knowledge_import_timeout_seconds,
            )
        except TimeoutError as exc:
            raise HTTPException(
                status_code=504, detail="Источник не ответил вовремя."
            ) from exc
        source = KnowledgeFileSource(
            document_id=document.document_id,
            title=document.title,
            source_url=document.url,
            product_sku=document.product_sku,
            section=document.section,
        )
        return await _store_file(repository, source, filename, content)
