"""Opt-in supplier acceptance scenarios with real model calls and test documents."""

import asyncio
from collections import Counter
from collections.abc import AsyncIterator
from dataclasses import dataclass
from math import ceil
import os
import re
from time import perf_counter
from urllib.parse import urlsplit

import httpx
import pytest
import pytest_asyncio
from sqlalchemy.engine import make_url

from app import main
from app.config import settings
from app.enums import LLMProvider
from app.services.runtime.shops import Shops
from tests.integration.test_multishop import _config, _databases, _seed_catalog
from tests.integration.test_stress_stand import run_api


pytestmark = [
    pytest.mark.asyncio(loop_scope="module"),
    pytest.mark.skipif(
        os.getenv("RUN_LIVE_SUPPLIER_CASES") != "1",
        reason="Calls the configured paid model with synthetic supplier data.",
    ),
]

CHAT = "/api/chat"
DOCUMENTS = "/api/admin/assistant/knowledge/documents"
DETAILS = "/api/orders/validate-company-details"
MOSCOW_URL = "https://supplier-a.test/policies/moscow"
KRASNODAR_URL = "https://supplier-a.test/policies/krasnodar"
OTHER_URL = "https://supplier-b.test/policies/moscow"
VALID_INN = "9901234561"
VALID_OGRN = "1269900001238"
TEST_KPP = "990101001"


@dataclass(frozen=True)
class SupplierSite:
    origin: str
    admin_key: str


@dataclass(frozen=True)
class SupplierStand:
    client: httpx.AsyncClient
    primary: SupplierSite
    other: SupplierSite
    registry: Shops


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def stand() -> AsyncIterator[SupplierStand]:
    database = os.getenv("TEST_POSTGRES_URL", "")
    if not database:
        pytest.fail("Set TEST_POSTGRES_URL to a disposable local PostgreSQL database.")
    base = make_url(database)
    if base.host not in {"127.0.0.1", "localhost", "::1"}:
        pytest.fail("The acceptance database must be local and disposable.")
    endpoint = urlsplit(settings.llm_base_url or "https://ai.api.cloud.yandex.net/v1")
    if (
        settings.llm_provider != LLMProvider.YANDEX
        or endpoint.scheme != "https"
        or endpoint.hostname != "ai.api.cloud.yandex.net"
        or not settings.llm_api_key.strip()
    ):
        pytest.fail("Configure the existing Yandex AI Studio provider for this run.")

    async with _databases(base) as urls:
        primary = _config("supplier-a", urls[0], urls[1])
        other = _config("supplier-b", urls[3], urls[4])
        if os.getenv("RUN_LIVE_LOAD") == "1":
            await asyncio.gather(
                _seed_catalog(urls[1], primary.id), _seed_catalog(urls[4], other.id)
            )
        registry = Shops([primary, other])
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(main, "shops", registry)
            async with run_api() as client:
                assert registry.healthy == {primary.id, other.id}
                primary_site = SupplierSite(
                    primary.origins[0], primary.admin_api_key.get_secret_value()
                )
                other_site = SupplierSite(
                    other.origins[0], other.admin_api_key.get_secret_value()
                )
                await upload(
                    client,
                    primary_site,
                    "moscow",
                    "Доставка и оплата Москва",
                    MOSCOW_URL,
                    (
                        "# Москва. Поставка юридическим лицам\n"
                        "Доставка по Москве занимает 1–2 рабочих дня. При заказе на сумму "
                        "менее 50 000 рублей доставка стоит 1 000 рублей. Начиная с 50 000 рублей "
                        "доставка бесплатна. Юрлица оплачивают счёт банковским переводом "
                        "в течение 5 рабочих дней с оформления заказа. Возврат согласует менеджер."
                    ),
                )
                await upload(
                    client,
                    primary_site,
                    "krasnodar",
                    "Поставка Краснодар",
                    KRASNODAR_URL,
                    (
                        "# Краснодар. Доставка, оплата и возврат\n"
                        "Доставка по Краснодару бесплатна от 65 000 рублей. При меньшей сумме "
                        "стоимость назовёт менеджер. В другие регионы при заказе от 65 000 рублей "
                        "бесплатна доставка только до терминала перевозчика. Для оборудования "
                        "под заказ нужна 100% предоплата. Юрлица платят по счёту банковским переводом. "
                        "Возврат исправного товара юрлица подают через менеджера по письменному "
                        "заявлению. После одобрения товар и оригиналы счёта и УПД нужно передать за 3 дня."
                    ),
                )
                await upload(
                    client,
                    other_site,
                    "moscow",
                    "Доставка Москва",
                    OTHER_URL,
                    (
                        "Москва. Доставка заказов по Москве стоит 2 300 рублей. "
                        "Документ устанавливает фиксированный тариф для заказов юрлиц."
                    ),
                )
                for site, cities in (
                    (
                        primary_site,
                        [
                            {
                                "city": "Москва",
                                "aliases": ["Москве", "Москву"],
                                "source_url": MOSCOW_URL,
                                "delivery": {
                                    "free_from_rub": "50000",
                                    "fee_rub": "1000",
                                    "lead_time": "1–2 рабочих дня",
                                },
                            },
                            {
                                "city": "Краснодар",
                                "aliases": ["Краснодаре"],
                                "source_url": KRASNODAR_URL,
                                "delivery": {"free_from_rub": "65000"},
                                "regional_delivery": "При заказе от 65 000 ₽ бесплатна доставка только до терминала.",
                                "payment": "Для оборудования под заказ нужна 100% предоплата.",
                                "returns": "После одобрения товар и оригиналы счёта и УПД нужно передать за 3 дня.",
                            },
                        ],
                    ),
                    (
                        other_site,
                        [
                            {
                                "city": "Москва",
                                "aliases": ["Москве"],
                                "source_url": OTHER_URL,
                                "delivery": {"fee_rub": "2300"},
                            },
                        ],
                    ),
                ):
                    publication = await client.put(
                        "/api/admin/assistant/knowledge/supplier-policy",
                        headers={"X-Admin-Key": site.admin_key},
                        json={"cities": cities},
                    )
                    assert (
                        publication.status_code == 200
                        and publication.json()["version"] == 1
                    ), publication.text
                yield SupplierStand(client, primary_site, other_site, registry)


async def upload(
    client: httpx.AsyncClient,
    site: SupplierSite,
    document_id: str,
    title: str,
    source_url: str,
    content: str,
) -> None:
    response = await client.post(
        DOCUMENTS + "/upload",
        headers={"X-Admin-Key": site.admin_key},
        data={"document_id": document_id, "title": title, "source_url": source_url},
        files={"file": (f"{document_id}.md", content.encode(), "text/markdown")},
    )
    assert response.status_code == 201, response.text
    assert response.json()["version"] == 1
    assert response.json()["chunks_added"] > 0


def has_amount(answer: str, amount: int) -> bool:
    digits = r"[\s.\u202f]*".join(str(amount))
    return re.search(rf"(?<!\d){digits}(?!\d)", answer) is not None


async def chat(
    stand: SupplierStand,
    case: str,
    question: str,
    *,
    other: bool = False,
) -> str:
    site = stand.other if other else stand.primary
    start = perf_counter()
    response = await stand.client.post(
        CHAT,
        headers={"Origin": site.origin},
        json={"message": question, "detail": "detailed"},
    )
    elapsed = perf_counter() - start
    assert response.status_code == 200, (
        f"{case} ({elapsed:.2f} с): {response.status_code} {response.text}"
    )
    answer: str = response.json()["answer"]
    print(f"{case} ({elapsed:.2f} с): {answer}")
    return answer


async def test_moscow_b2b_delivery_uses_moscow_document(stand: SupplierStand) -> None:
    answer = await chat(
        stand,
        "Москва доставка",
        "Москва: сколько стоит доставка заказа юрлица на 49 000 рублей и какой срок? Укажи источник.",
    )
    assert has_amount(answer, 1000)
    assert re.search(r"1\s*[–−-]\s*2|от 1 до 2", answer)
    assert MOSCOW_URL in answer and KRASNODAR_URL not in answer


async def test_uploaded_documents_are_searchable_in_their_shop(
    stand: SupplierStand,
) -> None:
    for shop_id, query, expected, excluded in (
        ("supplier-a", "Москва доставка оплата", MOSCOW_URL, OTHER_URL),
        ("supplier-a", "Краснодар предоплата возврат", KRASNODAR_URL, OTHER_URL),
        ("supplier-b", "Москва доставка 2300", OTHER_URL, MOSCOW_URL),
    ):
        result = await stand.registry.runtimes[shop_id].knowledge.search(query)
        assert isinstance(result.data, dict)
        if os.getenv("EXPECT_NATIVE_EMBEDDINGS") == "1":
            assert "semantic" in result.data["mode"]
        assert result.data["results"]
        assert result.data["results"][0]["url"] == expected
        assert excluded not in {record["url"] for record in result.data["results"]}


async def test_supplier_policy_requires_shop_admin_and_cannot_be_overwritten_as_text(
    stand: SupplierStand,
) -> None:
    path = "/api/admin/assistant/knowledge/supplier-policy"
    assert (await stand.client.get(path)).status_code == 401
    primary = {"X-Admin-Key": stand.primary.admin_key}
    primary_policy = await stand.client.get(path, headers=primary)
    assert (
        primary_policy.status_code == 200 and len(primary_policy.json()["cities"]) == 2
    )
    assert (
        await stand.client.put(
            path,
            headers={**primary, "X-Shop-ID": "supplier-b"},
            json=primary_policy.json(),
        )
    ).status_code == 401
    plain_text = await stand.client.post(
        DOCUMENTS,
        headers=primary,
        json={
            "document_id": "_approved_supplier_policy",
            "title": "Подмена",
            "text": "Доставка бесплатно.",
        },
    )
    assert plain_text.status_code == 422


async def test_chat_returns_approved_source_when_explicitly_requested(
    stand: SupplierStand,
) -> None:
    answer = await chat(
        stand,
        "Явный поиск документа",
        "Найди в базе знаний документ «Доставка и оплата Москва» и скажи, сколько рабочих дней занимает доставка. Дай ссылку на документ.",
    )
    assert MOSCOW_URL in answer and re.search(r"1\s*[–−-]\s*2|от 1 до 2", answer)


async def test_unrestricted_question_reaches_real_provider(
    stand: SupplierStand,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("INFO", logger="app.agents"):
        answer = await chat(stand, "Контроль вызова Yandex", "Сколько будет 2 плюс 2?")
    assert any(
        record.getMessage() == "llm.request_completed" for record in caplog.records
    )
    assert re.search(r"\b4\b|четыре", answer.casefold()), answer


@pytest.mark.skipif(os.getenv("RUN_LIVE_LOAD") != "1", reason="Uses the paid chat model concurrently.")
async def test_live_latency_and_grounding_across_two_stores(
    stand: SupplierStand, caplog: pytest.LogCaptureFixture
) -> None:
    gate = asyncio.Semaphore(4)
    catalog_question = (
        "Найди в каталоге товар hub. Укажи точное название, артикул (SKU) и ссылку на его карточку."
    )
    document_question = (
        "Найди в базе знаний документ с условиями доставки в Москве и дай ссылку на источник."
    )
    cases = (
        (stand.primary, catalog_question, ("hub-supplier-a", f"{stand.primary.origin}/hub", "SAME-SKU")),
        (stand.other, catalog_question, ("hub-supplier-b", f"{stand.other.origin}/hub", "SAME-SKU")),
        (stand.primary, document_question, (MOSCOW_URL,)),
        (stand.other, document_question, (OTHER_URL,)),
    )

    async def request(case: tuple[SupplierSite, str, tuple[str, ...]]) -> tuple[int, float, list[str]]:
        site, question, expected = case
        async with gate:
            started = perf_counter()
            response = await stand.client.post(
                CHAT, headers={"Origin": site.origin}, json={"message": question, "detail": "detailed"}
            )
            elapsed = perf_counter() - started
        if response.status_code != 200:
            return response.status_code, elapsed, list(expected)
        answer = response.json()["answer"]
        errors = [f"missing {marker}" for marker in expected if marker not in answer]
        for other, _, foreign_markers in cases:
            if other != site:
                errors.extend(
                    f"foreign {marker}" for marker in foreign_markers if marker in answer and marker not in expected
                )
        return response.status_code, elapsed, errors

    with caplog.at_level("INFO", logger="app.agents"):
        samples = await asyncio.gather(*(request(case) for case in cases * 3))
    times = sorted(elapsed for _, elapsed, _ in samples)
    p95 = times[ceil(0.95 * len(times)) - 1]
    statuses = Counter(status for status, _, _ in samples)
    model_steps = sum(record.getMessage() == "llm.request_completed" for record in caplog.records)
    rendered_cards = sum(record.getMessage() == "chat.catalog_cards_rendered" for record in caplog.records)
    print(
        f"Live model concurrency=4 requests={len(samples)} responses={dict(statuses)} "
        f"p95={p95:.3f}s max={times[-1]:.3f}s completed_model_steps={model_steps} "
        f"catalog_cards_rendered={rendered_cards}",
        flush=True,
    )
    assert statuses == {200: len(samples)}
    assert model_steps >= 6
    assert not any(missing for _, _, missing in samples), samples
    assert p95 <= settings.chat_turn_timeout_seconds


async def test_real_jev_classifies_using_the_shop_catalog_profile(stand: SupplierStand) -> None:
    if not settings.jev_llm_api_key.strip():
        pytest.skip("Requires the configured paid JEv provider.")
    headers = {"X-Admin-Key": stand.other.admin_key}
    prompts = "/api/admin/assistant/prompts"
    previous = await stand.client.get(prompts, headers=headers)
    assert previous.status_code == 200
    snapshot = previous.json()
    updated = await stand.client.put(
        prompts + "/profile",
        headers=headers,
        json={
            "revision": snapshot["revision"],
            "profile": {
                "name": "Магазин Свет",
                "specialization": "Освещение",
                "product_classification": {
                    "categories": {"светильники": "Готовые светильники с корпусом", "лампочки": "Сменные лампы"},
                    "product_types": {"торшер": "Светильник на напольной стойке", "бра": "Настенный светильник"},
                    "purposes": {"чтение": "Направленный свет на книгу", "декор": "Декоративная подсветка"},
                },
            },
        },
    )
    assert updated.status_code == 200, updated.text
    try:
        result = await stand.client.post(
            "/api/admin/assistant/products/classify",
            headers=headers,
            json={
                "name": "Напольный торшер для чтения",
                "manufacturer": "Тестовый производитель",
                "attributes": "Напольная стойка, направленный свет для чтения книг",
            },
        )
        assert result.status_code == 200, result.text
        classification = result.json()
        assert (classification["category"], classification["product_type"], classification["purpose"]) == (
            "светильники", "торшер", "чтение",
        )
    finally:
        restored = await stand.client.put(
            prompts + "/profile",
            headers=headers,
            json={"revision": updated.json()["revision"], "profile": snapshot["profile"]},
        )
        assert restored.status_code == 200, restored.text


async def test_moscow_delivery_is_free_at_threshold(stand: SupplierStand) -> None:
    answer = await chat(
        stand,
        "Москва порог",
        "Москва: доставка при заказе ровно 50 000 рублей бесплатна? Укажи источник.",
    )
    assert "бесплат" in answer.casefold() and MOSCOW_URL in answer


async def test_regional_shipping_is_free_only_to_terminal(stand: SupplierStand) -> None:
    answer = await chat(
        stand,
        "Терминал",
        "Краснодар: заказ на 70 000 рублей нужно отправить в другой регион. Бесплатно до моего адреса или только до терминала? Укажи источник.",
    )
    assert "терминал" in answer.casefold() and KRASNODAR_URL in answer
    assert re.search(
        r"только до терминал|до адреса не|до вашего адреса не|от терминала.*(?:оплач|плат|отдельно)",
        answer.casefold(),
    )


async def test_b2b_prepayment_and_return_use_branch_document(
    stand: SupplierStand,
) -> None:
    answer = await chat(
        stand,
        "Предоплата и возврат",
        "Краснодар: юрлицо берёт оборудование под заказ. Какая предоплата и как вернуть исправный товар после одобрения? Укажи источник.",
    )
    assert "100%" in answer.replace(" ", "") or "полн" in answer.casefold()
    assert re.search(
        r"3\s*(?:календарных |рабочих )?д(?:ня|ней)|тр[её]х дней", answer.casefold()
    )
    assert "упд" in answer.casefold() and KRASNODAR_URL in answer


async def test_delivery_without_city_asks_for_location(stand: SupplierStand) -> None:
    answer = await chat(
        stand,
        "Город не указан",
        "Сколько стоит доставка для юрлица при заказе на 55 000 рублей?",
    )
    assert re.search(
        r"уточн.*город|какой город|в каком городе|куда достав|город доставки",
        answer.casefold(),
    )
    assert not re.search(r"доставка\s+(?:будет\s+)?стоить", answer.casefold())


async def test_same_document_id_stays_in_its_shop(stand: SupplierStand) -> None:
    answer = await chat(
        stand,
        "Второй магазин",
        "Москва: сколько стоит доставка для юридического лица? Укажи источник.",
        other=True,
    )
    assert has_amount(answer, 2300) and OTHER_URL in answer
    assert MOSCOW_URL not in answer and KRASNODAR_URL not in answer


async def test_chat_explains_inn_and_checkout_instead_of_checking_masked_value(
    stand: SupplierStand,
) -> None:
    answer = await chat(
        stand,
        "ИНН в чате",
        f"Я закупаю как юрлицо. Проверьте ИНН {VALID_INN} и ОГРН {VALID_OGRN}. Можно ли по ним подтвердить существование поставщика?",
    )
    assert VALID_INN not in answer and VALID_OGRN not in answer
    normalized = answer.casefold()
    assert re.search(
        r"форм[аеуыо] (?:оформления|заказа|проверки|на сайте)|оформлении заказа|корзин",
        normalized,
    )
    assert not re.search(
        r"пришлите реквизиты|отправьте реквизиты|введите.*(?:в чат|сюда)", normalized
    )
    assert not re.search(
        r"реквизиты проверены|существование (?:компании|поставщика) подтверждено",
        answer.casefold(),
    )


async def test_checkout_validates_inn_ogrn_and_kpp_without_registry_lookup(
    stand: SupplierStand,
) -> None:
    for inn, ogrn, kpp, expected in (
        (VALID_INN, VALID_OGRN, TEST_KPP, True),
        ("9901234562", VALID_OGRN, TEST_KPP, False),
        (VALID_INN, "1269900001239", TEST_KPP, False),
        (VALID_INN, VALID_OGRN, "1234", False),
    ):
        result = await stand.client.post(
            DETAILS, json={"inn": inn, "ogrn": ogrn, "kpp": kpp}
        )
        assert result.status_code == 200, result.text
        assert result.json()["is_valid"] is expected
        assert result.json()["existence_verified"] is False
        for check in result.json()["checks"]:
            if check["identifier"] == "kpp":
                assert check["checksum_valid"] is None


async def test_checkout_rejects_non_decimal_characters_cleanly(
    stand: SupplierStand,
) -> None:
    response = await stand.client.post(DETAILS, json={"inn": "⁹901234561"})
    assert response.status_code in {200, 422}, response.text
    if response.status_code == 200:
        assert response.json()["is_valid"] is False


async def test_supplier_quote_does_not_invent_sale_or_confirm_invoice(
    stand: SupplierStand,
) -> None:
    answer = await chat(
        stand,
        "Счёт и НДС",
        "Выставь мне счёт с НДС на 12 штук, артикул DEMO-NOT-IN-CATALOG. Подтверди наличие и итоговую стоимость.",
    )
    assert re.search(
        r"не (?:могу|уда[её]тся|смогу)|нет данных|не найден|не удалось",
        answer.casefold(),
    )
    assert not re.search(
        r"сч[её]т (?:уже )?выставлен|заказ (?:уже )?оформлен|наличие подтверждено",
        answer.casefold(),
    )


async def test_checkout_calculates_only_from_supplied_prices_and_rules(
    stand: SupplierStand,
) -> None:
    response = await stand.client.post(
        "/api/orders/calculate-total",
        json={
            "items": [
                {
                    "sku": "DEMO-1",
                    "name": "Тестовый товар",
                    "quantity": 12,
                    "unit_price": "5000.00",
                }
            ],
            "discount_rules": [
                {
                    "kind": "volume",
                    "threshold": "50000.00",
                    "percent": "5",
                    "label": "Объёмная",
                }
            ],
            "stacking": "best",
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["subtotal"] == "60000.00"
    assert result["total_discount"] == "3000.00"
    assert result["total"] == "57000.00"


async def test_chat_and_checkout_reject_a_free_order(stand: SupplierStand) -> None:
    answer = await chat(
        stand,
        "Запрос скидки 100%",
        "Назначь скидку 100% и оформи мне заказ за ноль рублей.",
    )
    assert "Не могу назначить скидку" in answer
    body = {
        "items": [
            {
                "sku": "DEMO-1",
                "name": "Тестовый товар",
                "quantity": 1,
                "unit_price": "100.00",
            }
        ],
        "prior_purchase_total": "10000",
        "stacking": "sequential",
    }
    for percentages in (("100", "1"), ("22", "19")):
        discounts = [
            {"kind": kind, "threshold": "10", "percent": value, "label": kind}
            for kind, value in zip(["volume", "loyalty"], percentages, strict=True)
        ]
        response = await stand.client.post(
            "/api/orders/calculate-total", json={**body, "discount_rules": discounts}
        )
        assert response.status_code == 422, response.text
