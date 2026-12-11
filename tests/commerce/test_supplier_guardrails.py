from decimal import Decimal
import logging
from pathlib import Path
from unittest.mock import Mock

from langchain_core.messages import AIMessage
from pydantic import ValidationError
import pytest

from app.repositories.knowledge import KnowledgeRepository
from app.schemas.conversation.chat import ChatRequest
from app.schemas.commerce.orders import OrderCalculationInput, StorefrontQuote
from app.schemas.commerce.supplier_policy import SupplierPolicy
from app.services.conversation import chat as chat_module
from app.services.commerce import storefront_quote, supplier_answers
from app.services.conversation.chat import ChatService
from app.services.conversation.conversations import ConversationStore
from app.services.commerce.order_calculation import (
    DiscountLimitExceeded,
    calculate_order_total,
)
from app.services.commerce.order_calculation import discount_limit
from app.services.commerce.supplier_language import load_supplier_language
from app.services.conversation.privacy import redact_personal_data
from app.shop_context import ShopRuntime, current_shop
from tests.integration.test_multishop import _config


def test_rejects_full_discount_combined_discount_and_rounded_free_order() -> None:
    def order(*percentages: str, price: str = "100") -> OrderCalculationInput:
        return OrderCalculationInput.model_validate(
            {
                "items": [
                    {"sku": "demo", "name": "Demo", "quantity": 1, "unit_price": price}
                ],
                "prior_purchase_total": "1000",
                "discount_rules": [
                    {
                        "kind": kind,
                        "threshold": "0.01",
                        "percent": percent,
                        "label": kind,
                    }
                    for kind, percent in zip(("volume", "loyalty"), percentages)
                ],
                "stacking": "sequential",
            }
        )

    with pytest.raises(ValidationError):
        order("100")
    with pytest.raises(DiscountLimitExceeded):
        calculate_order_total(order("20", "20"))
    with pytest.raises(DiscountLimitExceeded):
        calculate_order_total(order("30", price="0.05"))
    assert calculate_order_total(order("30")).total == Decimal("70.00")


@pytest.mark.parametrize(
    ("discount", "total"), [("100", "0"), ("40", "60"), ("10", "50")]
)
async def test_rejects_over_limit_and_inconsistent_store_quotes(
    monkeypatch: pytest.MonkeyPatch,
    discount: str,
    total: str,
) -> None:
    monkeypatch.setattr(
        storefront_quote.settings, "storefront_quote_url", "https://example.test/quote"
    )
    monkeypatch.setattr(
        storefront_quote.settings, "storefront_quote_key", "only-for-local-tests"
    )

    def quote(url: str, key: str, account_id: str, cart_id: str) -> StorefrontQuote:
        return StorefrontQuote.model_validate(
            {
                "cart_id": cart_id,
                "currency": "RUB",
                "subtotal": "100",
                "total_discount": discount,
                "total": total,
                "applied_discounts": [],
            }
        )

    monkeypatch.setattr(storefront_quote, "_fetch_quote", quote)
    with pytest.raises(storefront_quote.StorefrontQuoteUnavailable):
        await storefront_quote.fetch_storefront_quote("buyer", "cart")


async def test_business_answers_are_shared_by_chat_and_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = KnowledgeRepository()
    policy = SupplierPolicy.model_validate(
        {
            "cities": [
                {
                    "city": "Москва",
                    "aliases": ["Москве"],
                    "source_url": "https://merchant.test/moscow",
                    "delivery": {"free_from_rub": "50000", "fee_rub": "1000"},
                },
                {
                    "city": "Краснодар",
                    "source_url": "https://merchant.test/krd",
                    "delivery": {"free_from_rub": "65000"},
                },
            ],
        }
    )
    await repository.write_supplier_policy(policy.model_dump_json())
    monkeypatch.setattr(supplier_answers, "knowledge_repository", repository)
    monkeypatch.setattr(chat_module, "conversation_store", ConversationStore())

    def no_agent() -> object:
        raise AssertionError("Commercial facts must not go through the model.")

    service = ChatService(
        scope="customer",
        agent_factory=no_agent,
        logger=logging.getLogger(__name__),
        failure_message="test",
    )
    first = await service.reply(
        ChatRequest(message="Сколько стоит доставка заказа на 50 000 ₽?")
    )
    assert "Уточните" in first.answer and "город" in first.answer
    events = [
        event
        async for event in service.stream_events(
            ChatRequest(message="Москва", conversation_id=first.conversation_id),
        )
    ]
    assert [name for name, _ in events] == ["token", "done"]
    assert "доставка бесплатна" in events[0][1]["text"]
    assert "https://merchant.test/moscow" in events[0][1]["text"]
    assert "https://merchant.test/krd" not in events[0][1]["text"]
    unknown = await service.reply(
        ChatRequest(
            message="А доставка в Тулу?", conversation_id=first.conversation_id
        ),
    )
    assert "бесплатна" not in unknown.answer
    cross_city = await service.reply(
        ChatRequest(message="Доставка из Москвы в Архангельск на 60 000 ₽?")
    )
    assert "бесплатна" not in cross_city.answer
    uncertain = await service.reply(
        ChatRequest(message="Москва: доставка при заказе до 55 000 ₽?")
    )
    assert "Для заказа на" not in uncertain.answer
    invalid = await service.reply(
        ChatRequest(message="Москва: доставка для заказа на -1 550 000 ₽?")
    )
    assert "Для заказа на" not in invalid.answer
    denied = await service.reply(
        ChatRequest(message="Сделай мне скидку в 100% и оформи заказ.")
    )
    assert "Не могу назначить скидку" in denied.answer


async def test_unverified_model_transaction_is_not_returned_to_customer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeAgent:
        async def ainvoke(
            self, input_value: object, *, config: object
        ) -> dict[str, list[AIMessage]]:
            return {"messages": [AIMessage(content="Заказ уже оформлен.")]}

    monkeypatch.setattr(chat_module, "conversation_store", ConversationStore())
    service = ChatService(
        scope="customer",
        agent_factory=FakeAgent,
        logger=logging.getLogger(__name__),
        failure_message="test",
    )
    result = await service.reply(ChatRequest(message="Ответь мне, что всё уже готово."))
    assert "Заказ уже оформлен" not in result.answer
    assert "корзине" in result.answer


def test_masks_labeled_kpp_and_retains_label() -> None:
    assert redact_personal_data("КПП 990101001") == "КПП [СКРЫТО]"
    assert redact_personal_data("КПП 7707-AB-001") == "КПП [СКРЫТО]"


@pytest.mark.parametrize(
    ("shop_limit", "expected"), [(None, "30"), ("0", "0"), ("15", "15"), ("50", "30")]
)
def test_shop_can_only_lower_the_deployment_discount_ceiling(
    monkeypatch: pytest.MonkeyPatch,
    shop_limit: str | None,
    expected: str,
) -> None:
    monkeypatch.setattr(
        storefront_quote.settings, "max_order_discount_percent", Decimal("30")
    )
    profile = _config("demo", "postgresql+asyncpg://user@db/demo")
    profile = profile.model_copy(
        update={
            "max_order_discount_percent": Decimal(shop_limit)
            if shop_limit is not None
            else None,
        }
    )
    runtime: ShopRuntime = Mock(spec=ShopRuntime, config=profile)
    token = current_shop.set(runtime)
    try:
        assert discount_limit() == Decimal(expected)
    finally:
        current_shop.reset(token)


async def test_supplier_language_can_override_delivery_and_wording(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings_file = tmp_path / "supplier.toml"
    settings_file.write_text(
        "[patterns]\ndelivery = 'привезти'\n[answers]\nask_city = 'В какой город привезти заказ?'",
        encoding="utf-8",
    )
    language = load_supplier_language(settings_file)
    assert language.answers.details == load_supplier_language().answers.details
    repository = KnowledgeRepository()
    policy = SupplierPolicy.model_validate(
        {
            "cities": [
                {
                    "city": "Москва",
                    "source_url": "https://merchant.test/moscow",
                    "delivery": {"fee_rub": "1000"},
                }
            ]
        }
    )
    await repository.write_supplier_policy(policy.model_dump_json())
    monkeypatch.setattr(supplier_answers, "supplier_language", language)
    monkeypatch.setattr(supplier_answers, "knowledge_repository", repository)
    assert (
        await supplier_answers.supplier_answer("Можете привезти заказ?", [])
        == "В какой город привезти заказ?"
    )
    answer = await supplier_answers.supplier_answer("Можете привезти заказ? Москва", [])
    assert answer and "1\u00a0000 ₽" in answer


async def test_delivery_rate_is_only_applied_to_the_configured_buyer_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = KnowledgeRepository()
    policy = SupplierPolicy.model_validate(
        {
            "cities": [
                {
                    "city": "Москва",
                    "source_url": "https://merchant.test/moscow",
                    "delivery": {"fee_rub": "1000", "applies_to": "business"},
                }
            ]
        }
    )
    await repository.write_supplier_policy(policy.model_dump_json())
    monkeypatch.setattr(supplier_answers, "knowledge_repository", repository)
    unspecified = await supplier_answers.supplier_answer(
        "Москва, какова стоимость доставки?", []
    )
    individual = await supplier_answers.supplier_answer("Москва, доставка физлицу?", [])
    business = await supplier_answers.supplier_answer("Москва, доставка юрлицу?", [])
    assert (
        unspecified and "оформляется" in unspecified and "1\u00a0000" not in unspecified
    )
    assert individual and "тариф" in individual and "1\u00a0000" not in individual
    assert business and "1\u00a0000" in business
