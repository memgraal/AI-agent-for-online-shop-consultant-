import hmac
import logging

from fastapi import Header, HTTPException

from app.api.shared.contracts import ADMIN_KEY_HEADER, OPERATOR_KEY_HEADER
from app.config import settings
from app.services.logging import log_event
from app.shop_context import current_shop, for_shop

logger = logging.getLogger("app.security")


def require_admin(
    x_admin_key: str | None = Header(
        default=None, alias=ADMIN_KEY_HEADER, description="Серверный ключ администратора магазина."
    ),
) -> None:
    key = for_shop(settings.admin_api_key, lambda shop: shop.config.admin_api_key.get_secret_value())
    if not key:
        log_event(logger, logging.ERROR, "admin.auth_not_configured")
        raise HTTPException(status_code=503, detail="Административный API не настроен.")

    if x_admin_key is None or not hmac.compare_digest(x_admin_key.encode(), key.encode()):
        log_event(logger, logging.WARNING, "admin.auth_failed")
        raise HTTPException(status_code=401, detail="Требуется доступ администратора.")

    log_event(logger, logging.INFO, "admin.auth_succeeded")


def require_operator(
    x_operator_key: str | None = Header(
        default=None, alias=OPERATOR_KEY_HEADER, description="Серверный ключ оператора магазина."
    ),
) -> None:
    shop = current_shop.get()
    key = settings.operator_api_key
    if shop is not None:
        shop_key = shop.config.operator_api_key
        key = shop_key.get_secret_value() if shop_key is not None else ""
    if len(key) < 32:
        raise HTTPException(status_code=503, detail="API оператора не настроен.")
    if x_operator_key is None or not hmac.compare_digest(x_operator_key.encode(), key.encode()):
        raise HTTPException(status_code=401, detail="Требуется ключ оператора магазина.")
