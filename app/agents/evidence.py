from ast import literal_eval
from dataclasses import dataclass
import logging
import re

from langchain_core.messages import HumanMessage, ToolMessage

from app.agents.state import AssistantState
from app.services.catalog.cards import public_source_url, render_catalog_card
from app.services.knowledge.knowledge_answers import render_document_evidence
from app.services.logging import log_event

logger = logging.getLogger("app.agents")
_SOURCE_TOOLS = {"search_catalog", "compare_products", "search_knowledge_base"}
_LINK = re.compile(
    r"(?P<label>!?\[[^\]\n]+\])\([ \t]*<?(?P<url>(?:[^\s<>()]|\([^\s<>()]*\))+)>?"
    r"(?:[ \t]+\"[^\"\n]*\")?[ \t]*\)|(?P<inline>https?://[^\s<>\"'`]+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TurnEvidence:
    question: str
    tool_names: frozenset[str | None]
    products: list[dict[str, object]]
    documents: list[dict[str, object]]
    catalog_cards_only: bool

    def direct_answer(self) -> str | None:
        if self.tool_names == {"search_knowledge_base"}:
            return render_document_evidence(self.documents)
        if self.catalog_cards_only:
            cards = _catalog_cards(self.products)
            if cards and len(cards) == len(self.products):
                return _join_catalog_cards(cards)
        return None


def read_turn_evidence(state: AssistantState) -> TurnEvidence:
    question: str = ""
    tool_names: set[str | None] = set()
    products: list[dict[str, object]] = []
    evidence: list[dict[str, object]] = []
    cards_only = True
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            question = str(message.content).casefold()
            break
        if not isinstance(message, ToolMessage):
            continue
        tool_names.add(message.name)
        cards_only = cards_only and message.name == "search_catalog" and message.artifact == "cards"
        if message.name not in _SOURCE_TOOLS:
            continue
        try:
            data: object = literal_eval(str(message.content))
        except (SyntaxError, ValueError):
            continue
        if isinstance(data, dict):
            rows = data.get("results", data.get("products", []))
            if isinstance(rows, list):
                target = evidence if message.name == "search_knowledge_base" else products
                target.extend(row for row in rows if isinstance(row, dict))
    return TurnEvidence(question, frozenset(tool_names), products, evidence, bool(tool_names) and cards_only)


def render_retrieved_data(sources: TurnEvidence) -> str | None:
    if not sources.tool_names.issubset(_SOURCE_TOOLS):
        return None
    if documents := render_document_evidence(sources.documents):
        return documents
    return _join_catalog_cards(_catalog_cards(sources.products)[:3])


def _catalog_cards(products: list[dict[str, object]]) -> list[str]:
    cards: list[str] = []
    for row in products:
        if not row.get("sku") or not row.get("name"):
            continue
        source = public_source_url(row.get("url"))
        if not source:
            continue
        cards.append(render_catalog_card(str(row["name"]), str(row["sku"]), source))
    return cards


def _join_catalog_cards(cards: list[str]) -> str | None:
    return "Карточки из каталога\n\n" + "\n\n".join(cards) if cards else None


def _check_links(answer: str, known_urls: set[str]) -> tuple[str, set[str]]:
    cited: set[str] = set()

    def retain_verified(match: re.Match[str]) -> str:
        if label := match["label"]:
            url = match["url"]
            if url in known_urls:
                cited.add(url)
                return match[0]
            return label.lstrip("!")[1:-1]
        reference = match[0]
        trailing = ".,;:!?)]}"
        url = reference
        while url and url not in known_urls and url[-1] in trailing:
            url = url[:-1]
        if url in known_urls:
            cited.add(url)
            return reference
        return reference[len(url):]

    checked = _LINK.sub(retain_verified, answer).strip()
    if checked != answer.strip():
        log_event(logger, logging.WARNING, "agent.unverified_source_link")
    return checked, cited


def verify_customer_answer(sources: TurnEvidence, answer: str) -> str:
    question, products, evidence = sources.question, sources.products, sources.documents
    known_urls = {url for row in products + evidence if (url := public_source_url(row.get("url")))}
    answer, cited = _check_links(answer, known_urls)

    claims: list[str] = re.findall(
        r"Артикул[ \t]*\(SKU\)[ \t]*:[ \t]*([^\r\n]*)",
        answer, flags=re.IGNORECASE,
    )
    verified: set[str] = {str(row["sku"]) for row in products if row.get("sku")}
    if any(
        claim.strip() not in verified
        and claim.partition(" · Цена:")[0].strip() not in verified
        for claim in claims
    ):
        log_event(logger, logging.WARNING, "agent.unverified_sku")
        return "Не удалось подтвердить артикулы по каталогу. Уточните модель товара."

    if "совместим" in question:
        citations: list[str] = [
            f'{row.get("title") or "Документ"}'
            + (f' · раздел {row["section"]}' if row.get("section") else "")
            + (f' · стр. {row["page"]}' if row.get("page") else "")
            + (f" · {url}" if (url := public_source_url(row.get("url"))) else "")
            + f': {row["snippet"]}'
            for row in evidence
            if row.get("snippet") and "совместим" in str(row["snippet"]).casefold()
        ]
        if citations:
            return "В источнике указано:\n" + "\n".join(citations[:2])
        return "Для проверки совместимости уточните артикулы обеих моделей."

    if not re.search(r"цен[ауые]|стоимост|сколько стоит|в наличии|наличие|остаток|осталось", question):
        additional_links: dict[str, str] = {}
        for row in products + evidence:
            url = public_source_url(row.get("url"))
            if url is None or url in cited or url in additional_links:
                continue
            if row in products:
                sku = str(row.get("sku") or "")
                if not sku or not re.search(rf"(?<![\w+./-]){re.escape(sku)}(?![\w+./-])", answer):
                    continue
            label = str(row.get("title") or row.get("name") or "Документ")
            suffix = f' · стр. {row["page"]}' if row.get("page") else ""
            additional_links[url] = f"{label}{suffix} · {url}"
            if len(additional_links) == 3:
                break
        if additional_links:
            return f"{answer}\n\nНайденные источники\n" + "\n".join(additional_links.values())
        return answer
    if not products:
        return "Не удалось подтвердить цену или наличие по каталогу. Уточните модель товара."

    lines: list[str] = []
    for row in products:
        price: object = "по запросу" if row.get("call_for_price") else row.get("price")
        quantity: object = row.get("stock_quantity")
        stock: str = "не указано"
        if isinstance(quantity, int):
            stock = f"{quantity} шт." if quantity > 0 else "нет в наличии"
        lines.append(
            f'{row.get("name") or "Товар"} · Артикул (SKU): {row.get("sku") or "не указан"}'
            f' · Цена: {price if price is not None else "не указана"} · Наличие: {stock}'
            + (f" · {url}" if (url := public_source_url(row.get("url"))) else "")
        )
    return "\n".join(lines)
