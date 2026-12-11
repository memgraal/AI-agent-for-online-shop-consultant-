"""Pure, database-free validation and calculation for explicitly supplied order data."""

from decimal import Decimal, ROUND_HALF_UP
import re

from app.config import settings
from app.enums import IdentifierKind
from app.schemas.commerce.orders import (
    AppliedDiscount,
    CompanyDetailsInput,
    CompanyDetailsValidation,
    IdentifierCheck,
    OrderCalculationInput,
    OrderCalculationResult,
)
from app.shop_context import current_shop

_CENT = Decimal("0.01")
_INN_10_WEIGHTS = (2, 4, 10, 3, 5, 9, 4, 6, 8)
_INN_11_WEIGHTS = (7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
_INN_12_WEIGHTS = (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
_KPP_FORMAT = re.compile(r"[0-9]{4}(?!00)[0-9A-Z]{2}[0-9]{3}")


class DiscountLimitExceeded(ValueError):
    """The order discount exceeds the configured limit."""


def discount_limit() -> Decimal:
    global_limit = settings.max_order_discount_percent
    shop = current_shop.get()
    shop_limit = shop.config.max_order_discount_percent if shop else None
    return min(global_limit, shop_limit) if shop_limit is not None else global_limit


def discount_within_limit(subtotal: Decimal, discount: Decimal, limit: Decimal) -> bool:
    if subtotal == 0:
        return discount == 0
    return 0 <= discount < subtotal and discount * 100 <= subtotal * limit


def validate_company_details(data: CompanyDetailsInput) -> CompanyDetailsValidation:
    checks = [_check_inn(data.inn)]
    if data.ogrn:
        checks.append(_check_ogrn(data.ogrn))
    if data.kpp:
        is_valid = _KPP_FORMAT.fullmatch(data.kpp) is not None
        checks.append(IdentifierCheck(
            identifier=IdentifierKind.KPP,
            value=data.kpp,
            format_valid=is_valid,
            checksum_valid=None,
            message=("КПП состоит из 9 знаков. В позициях 5 и 6 допустимы цифры или заглавные латинские буквы."
                     if not is_valid else "Формат КПП корректен."),
        ))
    return CompanyDetailsValidation(
        is_valid=all(check.format_valid and check.checksum_valid is not False for check in checks),
        checks=checks,
    )


def _check_inn(value: str) -> IdentifierCheck:
    if not value.isascii() or not value.isdigit() or len(value) not in {10, 12}:
        return IdentifierCheck(
            identifier=IdentifierKind.INN, value=value, format_valid=False, checksum_valid=None,
            message="ИНН должен содержать 10 цифр для организации или 12 цифр для ИП.",
        )
    digits = [int(char) for char in value]
    if len(digits) == 10:
        expected = _checksum(digits[:9], _INN_10_WEIGHTS)
        valid = digits[9] == expected
    else:
        first_check = _checksum(digits[:10], _INN_11_WEIGHTS)
        second_check = _checksum(digits[:11], _INN_12_WEIGHTS)
        valid = digits[10] == first_check and digits[11] == second_check
    return IdentifierCheck(
        identifier=IdentifierKind.INN, value=value, format_valid=True, checksum_valid=valid,
        message="Контрольная сумма ИНН корректна." if valid else "Контрольная сумма ИНН не совпадает.",
    )


def _check_ogrn(value: str) -> IdentifierCheck:
    if not value.isascii() or not value.isdigit() or len(value) not in {13, 15}:
        return IdentifierCheck(
            identifier=IdentifierKind.OGRN, value=value, format_valid=False, checksum_valid=None,
            message="ОГРН должен содержать 13 цифр, ОГРНИП — 15 цифр.",
        )
    divisor = 11 if len(value) == 13 else 13
    expected = (int(value[:-1]) % divisor) % 10
    valid = int(value[-1]) == expected
    return IdentifierCheck(
        identifier=IdentifierKind.OGRN, value=value, format_valid=True, checksum_valid=valid,
        message="Контрольная сумма ОГРН корректна." if valid else "Контрольная сумма ОГРН не совпадает.",
    )


def _checksum(digits: list[int], weights: tuple[int, ...]) -> int:
    return sum(digit * weight for digit, weight in zip(digits, weights, strict=True)) % 11 % 10


def calculate_order_total(data: OrderCalculationInput) -> OrderCalculationResult:
    limit = discount_limit()
    if any(rule.percent > limit for rule in data.discount_rules):
        raise DiscountLimitExceeded("Правило скидки превышает допустимый процент.")
    subtotal = _money(sum(
        (item.unit_price * item.quantity for item in data.items),
        start=Decimal("0"),
    ))
    qualifying = []
    for kind in ("volume", "loyalty"):
        base = subtotal if kind == "volume" else data.prior_purchase_total
        matching = [
            rule for rule in data.discount_rules
            if rule.kind == kind and base >= rule.threshold
        ]
        if matching:
            qualifying.append(max(matching, key=lambda rule: (rule.percent, rule.threshold)))

    if data.stacking == "best" and qualifying:
        qualifying = [max(qualifying, key=lambda rule: (rule.percent, rule.threshold))]

    current_total = subtotal
    applied: list[AppliedDiscount] = []
    for rule in qualifying:
        amount = _money(current_total * rule.percent / Decimal("100"))
        if amount == 0:
            continue
        current_total = _money(current_total - amount)
        applied.append(AppliedDiscount(
            kind=rule.kind,
            label=rule.label,
            percent=rule.percent,
            amount=amount,
        ))

    total_discount = subtotal - current_total
    if not discount_within_limit(subtotal, total_discount, limit):
        raise DiscountLimitExceeded("Суммарная скидка превышает допустимый процент.")
    return OrderCalculationResult(
        subtotal=subtotal,
        applied_discounts=applied,
        total_discount=total_discount,
        total=current_total,
        stacking=data.stacking,
    )


def _money(value: Decimal) -> Decimal:
    return value.quantize(_CENT, rounding=ROUND_HALF_UP)
