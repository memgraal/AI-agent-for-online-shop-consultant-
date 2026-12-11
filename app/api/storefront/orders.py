"""HTTP endpoints for local checkout validations that don't call an LLM."""

from fastapi import APIRouter, HTTPException

from app.api.shared.documentation import endpoint_docs
from app.schemas.commerce.orders import (
    CompanyDetailsInput,
    CompanyDetailsValidation,
    OrderCalculationInput,
    OrderCalculationResult,
)
from app.services.commerce.order_calculation import (
    DiscountLimitExceeded, calculate_order_total, validate_company_details,
)

router = APIRouter(prefix="/api/orders", tags=["checkout helpers"])


@router.post(
    "/validate-company-details",
    response_model=CompanyDetailsValidation,
    **endpoint_docs(
        "Проверить формат реквизитов",
        "Проверяет формат ИНН, ОГРН и КПП и контрольные цифры там, где они предусмотрены. Невалидность реквизита отражается в теле ответа. Запроса в реестр организаций нет.",
        examples={"identifiers": {"inn": "7707083893", "kpp": "770701001"}},
    ),
)
async def validate_company_details_api(
    request: CompanyDetailsInput,
) -> CompanyDetailsValidation:
    """Check Russian business identifier formats/checksums without external lookup."""
    return validate_company_details(request)


@router.post(
    "/calculate-total",
    response_model=OrderCalculationResult,
    **endpoint_docs(
        "Рассчитать предварительный итог заказа",
        "Считает предварительный итог по переданным данным. Серверный лимит действует на отдельные правила и суммарную скидку.",
        errors={422: "Недопустимый расчёт или превышен лимит скидки."},
        examples={
            "basket": {
                "items": [
                    {
                        "sku": "CAM-1",
                        "name": "Камера",
                        "quantity": 2,
                        "unit_price": "5000.00",
                    }
                ],
                "discount_rules": [
                    {
                        "kind": "volume",
                        "threshold": "10000",
                        "percent": "5",
                        "label": "Объёмная",
                    }
                ],
                "stacking": "best",
            }
        },
    ),
)
async def calculate_order_total_api(
    request: OrderCalculationInput,
) -> OrderCalculationResult:
    """Calculate a provisional total only from client-supplied prices and rules."""
    try:
        return calculate_order_total(request)
    except DiscountLimitExceeded as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
