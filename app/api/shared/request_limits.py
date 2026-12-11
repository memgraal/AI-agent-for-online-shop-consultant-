import asyncio

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.shared.contracts import ADMIN_ASSISTANT_PREFIX
from app.config import settings


class RequestBodyLimit:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.active_bodies = asyncio.Semaphore(settings.api_max_active_request_bodies)
        self.buffered_bytes = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH", "DELETE"}:
            await self.app(scope, receive, send)
            return

        if self.active_bodies.locked():
            await JSONResponse(status_code=503, content={"detail": "Сервис занят."}, headers={"Retry-After": "1"})(
                scope, receive, send
            )
            return
        async with self.active_bodies:
            await self._receive_body(scope, receive, send)

    async def _receive_body(self, scope: Scope, receive: Receive, send: Send) -> None:
        upload_path = f"{ADMIN_ASSISTANT_PREFIX}/knowledge/documents/upload"
        path: str = scope["path"]
        root_path: str = scope.get("root_path", "").rstrip("/")
        if root_path and path.startswith(f"{root_path}/"):
            path = path[len(root_path):]
        upload_limit = settings.knowledge_max_upload_bytes + 64 * 1024
        limit = (
            upload_limit
            if path == upload_path
            else settings.api_max_message_bytes
        )
        memory_limit = max(settings.api_request_body_memory_bytes, upload_limit)
        reserved = 0
        try:
            body = bytearray()
            try:
                async with asyncio.timeout(settings.api_request_body_timeout_seconds):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        chunk: bytes = message.get("body", b"")
                        if len(body) + len(chunk) > limit:
                            await JSONResponse(
                                status_code=413, content={"detail": "Размер запроса превышает лимит."}
                            )(scope, receive, send)
                            return
                        if self.buffered_bytes + len(chunk) > memory_limit:
                            await JSONResponse(
                                status_code=503, content={"detail": "Сервис занят."},
                                headers={"Retry-After": "1"},
                            )(scope, receive, send)
                            return
                        body.extend(chunk)
                        self.buffered_bytes += len(chunk)
                        reserved += len(chunk)
                        if not message.get("more_body", False):
                            break
            except TimeoutError:
                await JSONResponse(status_code=408, content={"detail": "Истекло время загрузки."})(
                    scope, receive, send
                )
                return

            async def replay() -> Message:
                nonlocal body, delivered
                if delivered:
                    return await receive()
                message: Message = {"type": "http.request", "body": bytes(body), "more_body": False}
                body.clear()
                delivered = True
                return message

            delivered = False
            await self.app(scope, replay, send)
        finally:
            self.buffered_bytes -= reserved
