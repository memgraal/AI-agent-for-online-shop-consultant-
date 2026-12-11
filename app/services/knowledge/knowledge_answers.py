"""Render source excerpts without generating facts absent from the source."""

import re
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, ValidationError

from app.repositories.knowledge import knowledge_repository
from app.services.conversation.privacy import redact_personal_data
from app.shop_context import for_shop


_DOCUMENT_REQUEST = re.compile(
    r"\b(?:по инструкци[ияи]|по паспорт[ауы]?|по сертификат[ауы]?|в базе знаний|"
    r"найди\w* (?:в |по )?документ\w*|что сказано в документ\w*|сошлись на инструкци\w*)"
)


class DocumentEvidence(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str
    snippet: str
    section: str | None = None
    page: int | None = None
    url: str | None = None
    source: str


def render_document_evidence(rows: list[dict[str, object]]) -> str | None:
    passages: list[str] = []
    for row in rows:
        try:
            item = DocumentEvidence.model_validate(row)
        except ValidationError:
            continue
        if not item.snippet.strip() or item.source != "uploaded_document":
            continue
        label = redact_personal_data(item.title)
        if item.section:
            label += f" · {redact_personal_data(item.section)}"
        if item.page:
            label += f" · стр. {item.page}"
        if item.url and not any(char.isspace() or ord(char) < 32 for char in item.url):
            try:
                parsed = urlsplit(item.url)
                if (
                    parsed.scheme in {"http", "https"}
                    and parsed.hostname
                    and parsed.username is None
                    and parsed.password is None
                ):
                    label += f" · {item.url}"
            except ValueError:
                pass
        passages.append(f"{label}\n«{redact_personal_data(item.snippet)[:700]}»")
        if len(passages) == 2:
            break
    return (
        "Фрагменты найденных документов\n\n" + "\n\n".join(passages)
        if passages
        else None
    )


async def answer_document_request(question: str) -> str | None:
    if not _DOCUMENT_REQUEST.search(question.casefold()):
        return None
    repository = for_shop(knowledge_repository, lambda shop: shop.knowledge)
    result = await repository.search(question)
    data = result.data
    rows = data.get("results") if isinstance(data, dict) else None
    cited = (
        render_document_evidence([row for row in rows if isinstance(row, dict)])
        if isinstance(rows, list)
        else None
    )
    return (
        cited
        or "В документах магазина не нашёл подтверждения. Уточните название документа или артикул."
    )
