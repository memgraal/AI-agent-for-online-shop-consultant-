import logging
from collections.abc import Awaitable, Callable
from typing import TypeVar

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.api.shared.documentation import endpoint_docs
from app.api.shared.contracts import ADMIN_ASSISTANT_PREFIX
from app.api.shared.auth import require_admin
from app.schemas.admin.admin_catalog import (
    AttributeNormalizationRequest,
    AttributeNormalizationResponse,
    DuplicateScanRequest,
    DuplicateScanResponse,
)
from app.schemas.admin.admin_product import (
    ProductClassificationDraft,
    ProductContentDraft,
    ProductContentInput,
)
from app.services.catalog.admin_catalog import (
    find_duplicate_candidates,
    normalize_product_attributes,
)
from app.services.catalog.admin_product import classify_product, generate_product_content
from app.services.runtime.configuration.agent_settings import refresh_agent_settings
from app.services.logging import log_event
from app.services.runtime.capacity.model_capacity import ModelOverloadedError

router = APIRouter(
    prefix=ADMIN_ASSISTANT_PREFIX,
    tags=["admin catalog"],
    dependencies=[Depends(require_admin)],
)
logger = logging.getLogger("app.api.admin_chat")
Result = TypeVar("Result", bound=BaseModel)


async def _catalog_operation(
    operation: Callable[[], Awaitable[Result]],
    *,
    error_event: str,
    failure_message: str,
    runtime_error_is_unavailable: bool = False,
) -> Result:
    try:
        await refresh_agent_settings()
        return await operation()
    except ModelOverloadedError as exc:
        raise HTTPException(
            status_code=503,
            detail="AI-сервис перегружен. Повторите запрос позже.",
            headers={"Retry-After": "5"},
        ) from exc
    except Exception as exc:
        if runtime_error_is_unavailable and isinstance(exc, RuntimeError):
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        log_event(logger, logging.ERROR, error_event, error_type=type(exc).__name__)
        raise HTTPException(status_code=502, detail=failure_message) from exc


@router.post(
    "/products/seo-draft",
    response_model=ProductContentDraft,
    **endpoint_docs(
        "Подготовить SEO-черновик товара",
        "Принимает название, производителя и исходные характеристики. Возвращает классификацию, описание, H1, метатеги и текст категории для проверки сотрудником.",
        protected=True,
        errors={
            502: "Модель не вернула корректный результат.",
            503: "Провайдер не настроен или временно недоступен.",
        },
        examples={
            "camera": {
                "name": "Уличная камера",
                "manufacturer": "Пример",
                "attributes": "Питание 12 В, корпус IP66",
            }
        },
    ),
)
async def create_product_seo_draft(request: ProductContentInput) -> ProductContentDraft:
    """Return a validated, fixed-schema product draft without chat reformatting."""
    return await _catalog_operation(
        lambda: generate_product_content(
            request.name, request.manufacturer, request.attributes
        ),
        error_event="admin.product_draft_request_failed",
        failure_message="Не удалось сформировать структурированный SEO-черновик.",
        runtime_error_is_unavailable=True,
    )


@router.post(
    "/products/classify",
    response_model=ProductClassificationDraft,
    **endpoint_docs(
        "Классифицировать товар",
        "Классификатор JEv выбирает категорию, тип и назначение из вариантов текущего магазина, "
        "а теги предлагает по исходным данным карточки. Без своих вариантов используются шаблоны по умолчанию.",
        protected=True,
        errors={
            502: "Модель не вернула корректный результат.",
            503: "Провайдер не настроен или временно недоступен.",
        },
        examples={
            "camera": {
                "name": "Уличная камера",
                "manufacturer": "Пример",
                "attributes": "Питание 12 В, корпус IP66",
            }
        },
    ),
)
async def classify_admin_product(
    request: ProductContentInput,
) -> ProductClassificationDraft:
    """Return JEv's validated product classification as a standalone schema."""
    return await _catalog_operation(
        lambda: classify_product(
            request.name, request.manufacturer, request.attributes
        ),
        error_event="admin.product_classification_request_failed",
        failure_message="Не удалось классифицировать товар.",
        runtime_error_is_unavailable=True,
    )


@router.post(
    "/catalog/normalize-attributes",
    response_model=AttributeNormalizationResponse,
    **endpoint_docs(
        "Нормализовать характеристики товаров",
        "Для каждого исходного атрибута возвращает предложенное название и значение, объяснение и оценку уверенности.",
        protected=True,
        errors={
            502: "Модель не вернула корректный результат.",
            503: "Провайдер не настроен или временно недоступен.",
        },
        examples={"power": {"attributes": [{"name": "Питание", "value": "12V DC"}]}},
    ),
)
async def normalize_catalog_attributes(
    request: AttributeNormalizationRequest,
) -> AttributeNormalizationResponse:
    return await _catalog_operation(
        lambda: normalize_product_attributes(request),
        error_event="admin.attribute_normalization_request_failed",
        failure_message="Не удалось нормализовать атрибуты.",
    )


@router.post(
    "/catalog/duplicate-candidates",
    response_model=DuplicateScanResponse,
    **endpoint_docs(
        "Найти возможные дубли товаров",
        "Сравнивает переданные карточки и возвращает пары для ручной проверки с оценкой и признаками совпадения. Принимает от 2 до 100 карточек.",
        protected=True,
        examples={
            "sku_match": {
                "products": [
                    {"sku": "CAM-1", "name": "Камера CAM-1"},
                    {"sku": "CAM-1", "name": "Уличная камера CAM-1"},
                ]
            }
        },
    ),
)
async def scan_catalog_duplicates(
    request: DuplicateScanRequest,
) -> DuplicateScanResponse:
    return find_duplicate_candidates(request)
