from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

from docx import Document
import pytest

from app.services.knowledge.documents.ingestion import (
    DocumentTooLarge,
    InvalidDocument,
    UnsupportedDocumentType,
    extract_document_pages,
)


def test_extracts_utf8_text_and_strips_bom():
    result = extract_document_pages("manual.txt", b"\xef\xbb\xbfPower: 12 V")

    assert result == [(None, "Power: 12 V")]


def test_extracts_docx_paragraphs_and_table_content():
    document = Document()
    document.add_paragraph("Инструкция по установке")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Питание"
    table.cell(0, 1).text = "12 В"
    buffer = BytesIO()
    document.save(buffer)

    result = extract_document_pages("manual.docx", buffer.getvalue())

    assert result == [(None, "Инструкция по установке\n\nПитание\t12 В")]


def test_rejects_unsupported_file_extensions():
    with pytest.raises(UnsupportedDocumentType):
        extract_document_pages("manual.xls", b"content")


def test_rejects_invalid_pdf_signature():
    with pytest.raises(InvalidDocument, match="не похож на PDF"):
        extract_document_pages("manual.pdf", b"not a pdf")


def test_rejects_empty_or_non_utf8_text():
    with pytest.raises(InvalidDocument, match="пуст"):
        extract_document_pages("empty.txt", b"")
    with pytest.raises(InvalidDocument, match="UTF-8"):
        extract_document_pages("manual.txt", b"\xff\xfe")


def test_rejects_files_over_configured_limit(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "knowledge_max_upload_bytes", 1024)

    with pytest.raises(DocumentTooLarge):
        extract_document_pages("manual.txt", b"a" * 1025)


def test_rejects_docx_with_excessive_uncompressed_size(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "knowledge_max_text_chars", 1000)
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"x" * 1_100_000)

    with pytest.raises(DocumentTooLarge, match="распаковываемых данных"):
        extract_document_pages("compressed.docx", buffer.getvalue())


def test_url_ingestion_rejects_non_allowlisted_and_non_public_hosts(monkeypatch) -> None:
    from app.config import settings
    from app.services.knowledge.documents import download

    monkeypatch.setattr(settings, "knowledge_url_hosts", "docs.example.test")
    with pytest.raises(download.InvalidDocument, match="HTTPS"):
        download.download_knowledge("https://other.example.test/manual.pdf")

    def lookup(host: str, port: int, *, type: int) -> list[tuple]:
        assert host == "docs.example.test"
        return [(0, 0, 0, "", ("127.0.0.1", port))]

    monkeypatch.setattr(download.socket, "getaddrinfo", lookup)
    with pytest.raises(download.InvalidDocument, match="публичным"):
        download.download_knowledge("https://docs.example.test/manual.pdf")


def test_url_ingestion_extracts_html_and_keeps_tls_hostname(monkeypatch) -> None:
    from email.message import Message
    from io import BytesIO

    from app.config import settings
    from app.services.knowledge.documents import download

    monkeypatch.setattr(settings, "knowledge_url_hosts", "docs.example.test")
    monkeypatch.setattr(download.socket, "getaddrinfo", lambda *args, **kwargs: [
        (0, 0, 0, "", ("93.184.216.34", 443)),
    ])

    class Response:
        status: int = 200
        headers: Message = Message()
        data: BytesIO = BytesIO(b"<script>hide()</script><h1>Manual</h1><p>24 V</p>")

        def read1(self, size: int) -> bytes:
            return self.data.read(size)

    response = Response()
    response.headers["Content-Type"] = "text/html; charset=utf-8"

    class Connection:
        def __init__(self, host: str, timeout: int) -> None:
            assert host == "docs.example.test"

        def request(self, method: str, path: str) -> None:
            assert (method, path) == ("GET", "/manual")

        def getresponse(self) -> Response:
            return response

        def close(self) -> None:
            pass

    monkeypatch.setattr(download, "HTTPSConnection", Connection)
    assert download.download_knowledge("https://docs.example.test/manual") == (
        "source.txt", b"Manual\n24 V",
    )
