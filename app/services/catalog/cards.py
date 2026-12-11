import asyncio
import logging
import re
from urllib.parse import urlsplit

from sqlalchemy.exc import SQLAlchemyError

from app.config import settings
from app.repositories.catalog import CatalogRepository
from app.services.conversation.privacy import redact_personal_data
from app.services.logging import log_event

logger = logging.getLogger("app.catalog")
_SKU_REQUEST = re.compile(
    r'(?P<card>карточка[ \t]+(?:по[ \t]+)?)?(?:sku|артикулу?(?:[ \t]+\(sku\))?)[ \t]*:[ \t]*'
    r'(?:"(?P<quoted>[\w .+/\-]{1,128})"|(?P<bare>[\w.+/\-]{1,128}))',
    re.IGNORECASE,
)


def requested_sku(message: str, *, follow_up: bool) -> str | None:
    match = _SKU_REQUEST.fullmatch(message.strip())
    if match is None or (follow_up and not match["card"]):
        return None
    return (match["quoted"] or match["bare"]).strip() or None


def public_source_url(value: object) -> str | None:
    if not isinstance(value, str) or any(char.isspace() or ord(char) < 32 for char in value):
        return None
    try:
        parsed = urlsplit(value)
        if parsed.scheme in {"http", "https"} and parsed.hostname and parsed.username is None:
            return value
    except ValueError:
        return None
    return None


def render_catalog_card(name: str, sku: str, url: str | None) -> str:
    title = f"{redact_personal_data(name)}\nАртикул (SKU): {sku}"
    return f"{title}\n{url}" if url else title


async def answer_exact_sku(repository: CatalogRepository, sku: str) -> str:
    try:
        async with asyncio.timeout(settings.catalog_lookup_timeout_seconds):
            cards = await repository.cards_by_sku(sku)
    except (OSError, SQLAlchemyError, TimeoutError) as exc:
        log_event(logger, logging.WARNING, "catalog.sku_lookup_unavailable", error_type=type(exc).__name__)
        return "Сейчас каталог недоступен. Попробуйте поискать товар позже."
    if cards is None:
        return "Сейчас каталог недоступен."
    if not cards:
        return "В открытом каталоге магазина нет карточки с таким артикулом."
    if len(cards) > 1:
        return "В каталоге найдено несколько товаров с таким артикулом. Уточните название или модель."
    card = cards[0]
    url = public_source_url(card.url)
    return render_catalog_card(card.name, card.sku, url)
