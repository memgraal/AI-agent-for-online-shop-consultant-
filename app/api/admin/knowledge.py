"""Administrator endpoints for knowledge documents and their lifecycle."""

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.api.shared.documentation import endpoint_docs
from app.api.shared.contracts import ADMIN_ASSISTANT_PREFIX
from app.api.shared.auth import require_admin
from app.repositories.knowledge import KnowledgeRepository, knowledge_repository
from app.schemas.content.knowledge import (
    KnowledgeDocumentInput,
    KnowledgeDocumentList,
    KnowledgeDocumentStored,
    KnowledgeDocumentVersion,
    KnowledgeUrlInput,
)
from app.schemas.commerce.supplier_policy import SUPPLIER_POLICY_DOCUMENT, SupplierPolicy
from app.repositories.knowledge.types import KnowledgeCapacityExceeded
from app.services.knowledge.documents.management import (
    KnowledgeFileSource,
    store_knowledge_text,
    store_knowledge_upload,
    store_knowledge_url,
)
from app.shop_context import for_shop
from app.tools.observability import clear_public_tool_cache

router = APIRouter(
    prefix=ADMIN_ASSISTANT_PREFIX,
    tags=["admin knowledge"],
    dependencies=[Depends(require_admin)],
)


def _knowledge() -> KnowledgeRepository:
    return for_shop(knowledge_repository, lambda shop: shop.knowledge)


@router.get("/knowledge/supplier-policy", response_model=SupplierPolicy,
            summary="Прочитать утверждённые условия поставщика")
async def get_supplier_policy() -> SupplierPolicy:
    body = await _knowledge().read_supplier_policy()
    if body is None:
        raise HTTPException(status_code=404, detail="Условия поставщика ещё не опубликованы.")
    return SupplierPolicy.model_validate_json(body)


@router.put("/knowledge/supplier-policy", response_model=KnowledgeDocumentStored,
            summary="Опубликовать утверждённые условия поставщика")
async def put_supplier_policy(policy: SupplierPolicy) -> KnowledgeDocumentStored:
    repository = _knowledge()
    if repository.storage_name == "process_memory":
        raise HTTPException(status_code=503, detail="Для публикации условий нужна PostgreSQL агента.")
    try:
        version = await repository.write_supplier_policy(policy.model_dump_json())
    except KnowledgeCapacityExceeded as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return KnowledgeDocumentStored(
        document_id=SUPPLIER_POLICY_DOCUMENT, chunks_added=1, version=version,
        storage=repository.storage_name,
    )


@router.post(
    "/knowledge/documents",
    response_model=KnowledgeDocumentStored,
    response_model_exclude_unset=True,
    **endpoint_docs(
        "Добавить текст в базу знаний",
        "Записывает текст и метаданные источника. Повторный `document_id` создаёт новую версию. Можно указать артикул, ссылку, раздел и страницу.",
        protected=True,
        errors={
            502: "Получен некорректный результат записи.",
            503: "Достигнут лимит базы знаний или магазин временно недоступен.",
        },
        examples={
            "manual": {
                "document_id": "cam-manual",
                "title": "Инструкция камеры",
                "text": "Поддерживается PoE.",
                "product_sku": "CAM-1",
                "page": 2,
            }
        },
    ),
)
async def add_knowledge_document(
    document: KnowledgeDocumentInput,
) -> KnowledgeDocumentStored:
    return await store_knowledge_text(_knowledge(), document)


@router.get(
    "/knowledge/documents",
    response_model=KnowledgeDocumentList,
    **endpoint_docs(
        "Получить список документов базы знаний",
        "Возвращает метаданные документов, число фрагментов, активные версии и признак архива. Текст файлов доступен агенту через поиск.",
        protected=True,
        errors={502: "Хранилище вернуло некорректный ответ."},
    ),
)
async def list_knowledge_documents() -> KnowledgeDocumentList:
    result = await _knowledge().list_documents()
    if not isinstance(result.data, list):
        raise HTTPException(
            status_code=502, detail="Хранилище знаний вернуло некорректный результат."
        )
    return KnowledgeDocumentList.model_validate(
        {"documents": result.data, "storage": _knowledge().storage_name}
    )


@router.get(
    "/knowledge/documents/{document_id}/versions",
    response_model=list[KnowledgeDocumentVersion],
    **endpoint_docs(
        "Получить версии документа",
        "Возвращает метаданные сохранённых версий по `document_id`. Пустой список означает, что доступных записей о версиях нет.",
        protected=True,
        errors={502: "Хранилище вернуло некорректный ответ."},
    ),
)
async def list_knowledge_document_versions(
    document_id: str,
) -> list[KnowledgeDocumentVersion]:
    result = await _knowledge().list_document_versions(document_id)
    if not isinstance(result.data, list):
        raise HTTPException(
            status_code=502, detail="Хранилище знаний вернуло некорректный результат."
        )
    return [KnowledgeDocumentVersion.model_validate(item) for item in result.data]


@router.post(
    "/knowledge/documents/{document_id}/archive",
    status_code=204,
    **endpoint_docs(
        "Архивировать документ",
        "Исключает документ из поиска и сохраняет его для восстановления. При успехе ответ 204 без тела.",
        protected=True,
        errors={404: "Документ не найден или недоступен для этой операции."},
    ),
)
async def archive_knowledge_document(document_id: str) -> None:
    if not await _knowledge().archive_document(document_id):
        raise HTTPException(status_code=404, detail="Документ не найден.")
    clear_public_tool_cache()


@router.post(
    "/knowledge/documents/{document_id}/restore",
    status_code=204,
    **endpoint_docs(
        "Восстановить документ из архива",
        "Возвращает заархивированный документ в поиск. При успехе ответ 204 без тела.",
        protected=True,
        errors={404: "Документ не найден или недоступен для этой операции."},
    ),
)
async def restore_knowledge_document(document_id: str) -> None:
    if not await _knowledge().restore_document(document_id):
        raise HTTPException(status_code=404, detail="Документ не найден.")
    clear_public_tool_cache()


@router.delete(
    "/knowledge/documents/{document_id}",
    status_code=204,
    **endpoint_docs(
        "Удалить документ из базы знаний",
        "Убирает документ из поиска и списка. В PostgreSQL удаление помечается в записи. При успехе ответ 204 без тела.",
        protected=True,
        errors={404: "Документ не найден или недоступен для этой операции."},
    ),
)
async def delete_knowledge_document(document_id: str) -> None:
    if not await _knowledge().delete_document(document_id):
        raise HTTPException(status_code=404, detail="Документ не найден.")
    clear_public_tool_cache()


@router.post(
    "/knowledge/documents/upload",
    status_code=201,
    response_model=KnowledgeDocumentStored,
    **endpoint_docs(
        "Загрузить файл в базу знаний",
        "Принимает `multipart/form-data`: обязательные поля `file`, `document_id` и `title`. Форматы TXT, MD, PDF и DOCX. При повторном ID создаётся версия. Код 422 также возвращается, если из файла не удалось извлечь текст.",
        protected=True,
        errors={
            413: "Размер файла, текста или PDF превышает допустимый лимит.",
            415: "Формат файла не поддерживается.",
            503: "Достигнут лимит базы знаний или магазин временно недоступен.",
        },
    ),
)
async def upload_knowledge_document(
    document_id: str = Form(min_length=1, max_length=200),
    title: str = Form(min_length=1, max_length=500),
    file: UploadFile = File(...),
    source_url: str = Form(default="", max_length=2000),
    product_sku: str = Form(default="", max_length=200),
    section: str = Form(default="", max_length=500),
) -> KnowledgeDocumentStored:
    source = KnowledgeFileSource(
        document_id=document_id,
        title=title,
        source_url=source_url,
        product_sku=product_sku,
        section=section,
    )
    return await store_knowledge_upload(_knowledge(), source, file)


@router.post(
    "/knowledge/documents/from-url",
    status_code=201,
    response_model=KnowledgeDocumentStored,
    **endpoint_docs(
        "Импортировать документ по HTTPS",
        "Загружает материал с публичного HTTPS-домена из списка разрешённых для магазина. Возвращает ID, версию и число фрагментов. Код 422 также возвращается, если из источника не удалось извлечь текст.",
        protected=True,
        errors={
            413: "Размер файла, текста или PDF превышает допустимый лимит.",
            415: "Формат файла не поддерживается.",
            503: "Достигнут лимит базы знаний или магазин временно недоступен.",
            504: "Истёк таймаут импорта.",
        },
        examples={
            "manual_link": {
                "document_id": "cam-manual",
                "title": "Инструкция камеры",
                "url": "https://docs.example.com/camera.pdf",
            }
        },
    ),
)
async def add_knowledge_url(document: KnowledgeUrlInput) -> KnowledgeDocumentStored:
    return await store_knowledge_url(_knowledge(), document)
