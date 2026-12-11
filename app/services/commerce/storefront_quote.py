"""Fetch an account-scoped cart quote from the configured store backend."""

import asyncio
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import ValidationError

from app.config import settings
from app.schemas.commerce.orders import StorefrontQuote
from app.services.commerce.order_calculation import discount_limit, discount_within_limit
from app.shop_context import current_shop


class StorefrontQuoteUnavailable(RuntimeError):
    """The store backend did not supply a valid quote."""


class StorefrontCartNotFound(RuntimeError):
    """The store reports that the cart is unavailable to this account."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl) -> None:
        return None


def _fetch_quote(url: str, key: str, account_id: str, cart_id: str) -> StorefrontQuote:
    request: Request = Request(
        url,
        data=json.dumps({"customer_id": account_id, "cart_id": cart_id}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        limit = settings.storefront_quote_max_response_bytes
        with build_opener(_NoRedirect()).open(
            request, timeout=settings.storefront_quote_socket_timeout_seconds,
        ) as response:
            body: bytes = response.read(limit + 1)
        if len(body) > limit:
            raise StorefrontQuoteUnavailable
        quote: StorefrontQuote = StorefrontQuote.model_validate_json(body)
        if quote.cart_id != cart_id:
            raise StorefrontQuoteUnavailable
        return quote
    except HTTPError as exc:
        if exc.code in (403, 404):
            raise StorefrontCartNotFound from exc
        raise StorefrontQuoteUnavailable from exc
    except (OSError, URLError, ValidationError) as exc:
        raise StorefrontQuoteUnavailable from exc


async def fetch_storefront_quote(account_id: str, cart_id: str) -> StorefrontQuote:
    url: str = settings.storefront_quote_url
    key: str = settings.storefront_quote_key
    shop = current_shop.get()
    if shop is not None:
        url = shop.config.storefront_quote_url
        shop_key = shop.config.storefront_quote_key
        key = shop_key.get_secret_value() if shop_key is not None else ""
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or not key:
        raise StorefrontQuoteUnavailable
    try:
        quote = await asyncio.wait_for(
            asyncio.to_thread(_fetch_quote, url, key, account_id, cart_id),
            timeout=settings.storefront_quote_timeout_seconds,
        )
    except TimeoutError as exc:
        raise StorefrontQuoteUnavailable from exc
    limit = discount_limit()
    if (
        quote.total != quote.subtotal - quote.total_discount
        or not discount_within_limit(quote.subtotal, quote.total_discount, limit)
        or (
            quote.applied_discounts
            and sum(item.amount for item in quote.applied_discounts) != quote.total_discount
        )
        or any(item.percent > limit for item in quote.applied_discounts)
    ):
        raise StorefrontQuoteUnavailable
    return quote
