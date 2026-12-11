from collections.abc import Callable

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.websockets import WebSocket

from app.api.shared.contracts import (
    ADMIN_KEY_HEADER,
    ADMIN_PREFIX,
    CHAT_PREFIX,
    OPERATOR_PREFIX,
    OPERATOR_KEY_HEADER,
    OPERATOR_QUEUE_PREFIX,
    SHOP_ID_HEADER,
    STOREFRONT_KEY_HEADER,
    STOREFRONT_PREFIX,
    matches_prefix,
)
from app.services.runtime.shops import ShopAccess, Shops
from app.shop_context import current_shop


def _request_path(scope: Scope) -> str:
    path = scope["path"]
    root_path = scope.get("root_path", "").rstrip("/")
    if root_path and (path == root_path or path.startswith(root_path + "/")):
        return path[len(root_path) :]
    return path


class ShopRouting:
    """Keep the resolved shop bound for the full HTTP stream or WebSocket."""

    def __init__(self, app: ASGIApp, get_shops: Callable[[], Shops]) -> None:
        self.app = app
        self.get_shops = get_shops

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        shops = self.get_shops()
        if (
            not shops.configs
            or scope["type"] not in {"http", "websocket"}
            or scope.get("method") == "OPTIONS"
        ):
            await self.app(scope, receive, send)
            return
        path = _request_path(scope)
        storefront = matches_prefix(path, STOREFRONT_PREFIX)
        operator = matches_prefix(path, OPERATOR_QUEUE_PREFIX)
        private = storefront or operator or matches_prefix(path, ADMIN_PREFIX)
        public = matches_prefix(path, CHAT_PREFIX) or matches_prefix(
            path, OPERATOR_PREFIX
        )
        if not (private or public):
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        origin = headers.get("origin", "").rstrip("/")
        origin_shop = shops.origins.get(origin)
        if private:
            access: ShopAccess
            if operator:
                access, header_name = "operator", OPERATOR_KEY_HEADER
            elif storefront:
                access, header_name = "storefront", STOREFRONT_KEY_HEADER
            else:
                access, header_name = "admin", ADMIN_KEY_HEADER
            shop_id = shops.authenticated_shop(
                headers.get(header_name, ""), access=access
            )
            if shop_id is None or headers.get(SHOP_ID_HEADER, shop_id) != shop_id:
                await JSONResponse(
                    {"detail": "Требуется ключ доступа магазина."}, status_code=401
                )(
                    scope,
                    receive,
                    send,
                )
                return
        else:
            shop_id = origin_shop
        if shop_id is None or (origin and origin_shop != shop_id):
            if scope["type"] == "websocket":
                await WebSocket(scope, receive, send).close(
                    code=1008, reason="Shop not allowed"
                )
            else:
                await JSONResponse(
                    {"detail": "Магазин не определён."}, status_code=403
                )(
                    scope,
                    receive,
                    send,
                )
            return
        shop = shops.runtimes.get(shop_id)
        if shop is None or shop_id not in shops.healthy:
            if scope["type"] == "websocket":
                await WebSocket(scope, receive, send).close(
                    code=1013, reason="Shop unavailable"
                )
            else:
                await JSONResponse(
                    {"detail": "Магазин временно недоступен."}, status_code=503
                )(
                    scope,
                    receive,
                    send,
                )
            return
        token = current_shop.set(shop)
        try:
            await self.app(scope, receive, send)
        finally:
            current_shop.reset(token)
