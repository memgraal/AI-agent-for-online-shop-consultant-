"""Download administrator-approved knowledge sources over HTTPS."""

from http.client import HTTPSConnection, HTTPException
from html.parser import HTMLParser
from ipaddress import ip_address
from pathlib import PurePosixPath
import socket
from time import monotonic
from urllib.parse import unquote, urlsplit

from app.config import settings
from app.shop_context import for_shop
from app.services.knowledge.documents.ingestion import DocumentTooLarge, InvalidDocument, UnsupportedDocumentType


class _VisibleText(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.hidden: int = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "template"}:
            self.hidden += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "template"} and self.hidden:
            self.hidden -= 1

    def handle_data(self, data: str) -> None:
        if not self.hidden and data.strip():
            self.parts.append(data.strip())


def download_knowledge(url: str) -> tuple[str, bytes]:
    configured_hosts = for_shop(settings.knowledge_url_hosts, lambda shop: shop.config.knowledge_url_hosts)
    allowed: set[str] = {host.strip().lower() for host in configured_hosts.split(",") if host.strip()}
    try:
        parsed = urlsplit(url)
        host: str = parsed.hostname or ""
        safe: bool = (
            parsed.scheme == "https" and host in allowed and parsed.port in (None, 443)
            and parsed.username is None and parsed.password is None
            and not parsed.fragment and not any(ord(char) < 32 for char in url)
        )
    except ValueError as exc:
        raise InvalidDocument("Некорректный URL источника.") from exc
    if not safe:
        raise InvalidDocument("Разрешены HTTPS-адреса настроенных источников.")
    timeout = settings.knowledge_download_timeout_seconds
    deadline: float = monotonic() + timeout
    connection: HTTPSConnection = HTTPSConnection(host, timeout=timeout)
    try:
        addresses: list[str] = sorted({
            str(info[4][0]) for info in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        })
        if not addresses or any(not ip_address(address).is_global for address in addresses):
            raise InvalidDocument("Адрес источника должен быть публичным.")
        # Pin the connection to the vetted address. TLS still verifies the original hostname.
        def connect_pinned(
            address: tuple[str, int], timeout: float | None = None,
            source_address: tuple[str, int] | None = None,
        ) -> socket.socket:
            remaining: float = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError
            return socket.create_connection((addresses[0], 443), remaining, source_address)

        setattr(connection, "_create_connection", connect_pinned)
        path: str = parsed.path or "/"
        connection.request("GET", path + ("?" + parsed.query if parsed.query else ""))
        response = connection.getresponse()
        if response.status != 200:
            raise InvalidDocument("Источник не вернул документ. Перенаправления отключены.")
        data: bytearray = bytearray()
        limit: int = settings.knowledge_max_upload_bytes
        while len(data) <= limit:
            if monotonic() >= deadline:
                raise TimeoutError
            chunk: bytes = response.read1(min(65536, limit + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
        if len(data) > limit:
            raise DocumentTooLarge("Размер файла превышает лимит загрузки.")
        if response.headers.get_content_type() == "text/html":
            reader: _VisibleText = _VisibleText()
            reader.feed(data.decode(response.headers.get_content_charset() or "utf-8"))
            reader.close()
            return "source.txt", "\n".join(reader.parts).encode()
        filename: str = PurePosixPath(unquote(path)).name
        if not filename:
            raise UnsupportedDocumentType("Источник не указал поддерживаемый тип файла.")
        return filename, bytes(data)
    except (OSError, HTTPException, UnicodeError, LookupError, ValueError) as exc:
        if isinstance(exc, (InvalidDocument, DocumentTooLarge, UnsupportedDocumentType)):
            raise
        raise InvalidDocument("Не удалось загрузить источник.") from exc
    finally:
        connection.close()
