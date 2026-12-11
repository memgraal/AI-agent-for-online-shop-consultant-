"""Resolve commercial facts using approved store policy and checkout boundaries."""

from decimal import Decimal
import re

from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import ValidationError

from app.repositories.knowledge import knowledge_repository
from app.schemas.commerce.supplier_policy import (
    CityPolicy,
    DeliveryTerms,
    SupplierPolicy,
)
from app.services.commerce.supplier_language import supplier_language
from app.services.logging import log_event
from app.services.conversation.privacy import redact_personal_data
from app.shop_context import for_shop
import logging


_DETAILS = re.compile(r"\b(?:инн|огрн(?:ип)?|кпп|егрюл|егрип|реквизит\w*)\b")
_QUOTE = re.compile(
    r"скидк\w*|дисконт\w*|\bндс\b|\b(?:сч[её]т\w*|корзин\w*|коммерческ\w+ предложени\w*)\b|\bоформ\w* заказ\b"
)
_AMOUNT = re.compile(
    r"(?<![\w+−.-])([+−-]?)(\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d{1,12})(?:[,.](\d{1,2}))?\s*(тыс\.?\s*)?(?:₽|руб\w*)(?!\w)"
)
_UNCERTAIN_AMOUNT = re.compile(
    r"\b(?:до|от|около|примерно|порядка|больше|меньше|выше|ниже)\s+(?:чем\s+)?$"
)
_TRANSACTION_CLAIM = re.compile(
    r"(?:сч[её]т|заказ)\s+(?:успешно |уже )?(?:выставлен|оформлен|создан|оплачен)"
    r"|(?:применил[аи]?|предоставил[аи]?|назначил[аи]?)\s+(?:вам\s+)?скидк"
    r"|скидк\w*\s+(?:уже\s+)?(?:применен[ао]?|назначен[ао]?|предоставлен[ао]?)"
    r"|(?:your\s+)?(?:invoice|order|discount)\s+(?:has been |is )?(?:issued|placed|applied)"
    r"|(?:скидк\w*|discount)\s*(?:в\s+|of\s+)?\d+(?:[,.]\d+)?\s*(?:%|процент)"
    r"|\d+(?:[,.]\d+)?\s*%\s+(?:скидк\w*|discount)",
    re.IGNORECASE,
)


def filter_unverified_transaction(answer: str) -> str:
    return (
        supplier_language.answers.checkout
        if _TRANSACTION_CLAIM.search(answer)
        else answer
    )


def _city_matches(policy: SupplierPolicy, text: str) -> list[CityPolicy]:
    return [
        city
        for city in policy.cities
        if any(
            re.search(
                rf"(?<!\w){re.escape(alias.casefold().replace('ё', 'е'))}(?!\w)", text
            )
            for alias in (city.city, *city.aliases)
        )
    ]


def _rubles(amount: Decimal) -> str:
    whole, fractional = f"{amount:,.2f}".split(".")
    return whole.replace(",", "\u00a0") + (
        f",{fractional}" if fractional != "00" else ""
    )


def _delivery_text(terms: DeliveryTerms, question: str) -> list[str]:
    is_business = supplier_language.patterns.business.search(question) is not None
    is_individual = supplier_language.patterns.individual.search(question) is not None
    if terms.applies_to != "all":
        if is_business == is_individual:
            return [supplier_language.answers.ask_buyer]
        if is_business != (terms.applies_to == "business"):
            return [supplier_language.answers.unknown_buyer_tariff]
    matches = list(_AMOUNT.finditer(question))
    amount: Decimal | None = None
    if len(matches) == 1:
        match = matches[0]
        sign, whole, fraction, thousands = match.groups(default="")
        if sign not in {"-", "−"} and not _UNCERTAIN_AMOUNT.search(
            question[: match.start()]
        ):
            amount = Decimal(
                re.sub(r"\s", "", whole) + ("." + fraction if fraction else "")
            )
            if thousands:
                amount *= 1000
    parts: list[str] = []
    if (
        amount is not None
        and terms.free_from_rub is not None
        and amount >= terms.free_from_rub
    ):
        parts.append(f"Для заказа на {_rubles(amount)} ₽ доставка бесплатна.")
    else:
        if terms.fee_rub is not None:
            prefix = (
                f"При заказе ниже {_rubles(terms.free_from_rub)} ₽ "
                if terms.free_from_rub is not None
                else ""
            )
            parts.append(
                f"{prefix}доставка стоит {_rubles(terms.fee_rub)} ₽.".capitalize()
            )
        elif terms.free_from_rub is not None:
            parts.append(
                f"Стоимость доставки ниже {_rubles(terms.free_from_rub)} ₽ уточнит менеджер."
            )
        if terms.free_from_rub is not None:
            parts.append(f"От {_rubles(terms.free_from_rub)} ₽ доставка бесплатна.")
    if terms.lead_time:
        parts.append(f"Срок доставки — {terms.lead_time.rstrip('.')}.")
    return parts


async def supplier_answer(user_text: str, messages: list[BaseMessage]) -> str | None:
    question = user_text.casefold().replace("ё", "е")
    if _DETAILS.search(question):
        return supplier_language.answers.details
    patterns = supplier_language.patterns
    terms_requested = patterns.matches_policy(question)
    previous: HumanMessage | None = None
    if not terms_requested:
        if _QUOTE.search(question):
            return supplier_language.answers.checkout
        previous = next(
            (
                message
                for message in reversed(messages[:-1])
                if isinstance(message, HumanMessage)
            ),
            None,
        )
        if previous is None or not patterns.matches_policy(previous.text.casefold()):
            return None
        if not re.fullmatch(r"(?:в |для )?[а-я -]{2,80}[.!? ]*", question):
            return None

    repository = for_shop(knowledge_repository, lambda shop: shop.knowledge)
    raw_policy = await repository.read_supplier_policy()
    if raw_policy is None:
        if not terms_requested:
            return None
        return supplier_language.answers.missing_policy
    try:
        policy = SupplierPolicy.model_validate_json(raw_policy)
    except ValidationError:
        log_event(logging.getLogger(__name__), logging.ERROR, "supplier_policy.invalid")
        return supplier_language.answers.missing_policy

    cities = _city_matches(policy, question)
    if not terms_requested:
        if previous is None:
            return None
        previous_question = previous.text.casefold().replace("ё", "е")
        if not cities and (
            patterns.business.fullmatch(question)
            or patterns.individual.fullmatch(question)
        ):
            cities = _city_matches(policy, previous_question)
            previous_question += f" {question}"
        if not cities:
            return None
        question = previous_question
    if len(cities) != 1:
        return supplier_language.answers.ask_city

    city = cities[0]
    sections: list[str] = []
    if patterns.regional.search(question):
        if city.regional_delivery:
            sections.append(city.regional_delivery)
    elif patterns.delivery.search(question) and city.delivery:
        sections.extend(_delivery_text(city.delivery, question))
    if patterns.pickup.search(question) and city.pickup:
        sections.append(city.pickup)
    if patterns.payment.search(question) and city.payment:
        sections.append(city.payment)
    if (
        patterns.returns.search(question)
        or patterns.returns_in_policy_question.search(question)
    ) and city.returns:
        sections.append(city.returns)
    if not sections:
        return f"В утверждённых условиях для города {city.city} этого правила нет. Уточните у менеджера."
    return (
        redact_personal_data(f"{city.city}\n\n" + "\n".join(sections))
        + f"\n\nИсточник: {city.source_url}"
    )
