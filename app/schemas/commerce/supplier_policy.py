"""Approved supplier terms and their source documents."""

from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StringConstraints,
    model_validator,
)


SUPPLIER_POLICY_DOCUMENT = "_approved_supplier_policy"
PolicyText = Annotated[str, StringConstraints(min_length=1, max_length=1200)]
CityName = Annotated[str, StringConstraints(min_length=2, max_length=80)]


class PolicyModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DeliveryTerms(PolicyModel):
    applies_to: Literal["all", "business", "individual"] = "all"
    free_from_rub: Decimal | None = Field(
        default=None, gt=0, decimal_places=2, max_digits=14
    )
    fee_rub: Decimal | None = Field(default=None, ge=0, decimal_places=2, max_digits=14)
    lead_time: PolicyText | None = None


class CityPolicy(PolicyModel):
    city: CityName
    aliases: list[CityName] = Field(default_factory=list, max_length=12)
    source_url: HttpUrl
    delivery: DeliveryTerms | None = None
    regional_delivery: PolicyText | None = None
    pickup: PolicyText | None = None
    payment: PolicyText | None = None
    returns: PolicyText | None = None


class SupplierPolicy(PolicyModel):
    cities: list[CityPolicy] = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def unique_city_names(self) -> Self:
        names: set[str] = set()
        for city in self.cities:
            city_names = {
                name.casefold().replace("ё", "е") for name in (city.city, *city.aliases)
            }
            if names.intersection(city_names):
                raise ValueError(
                    "Название города и его варианты должны указывать на один набор условий."
                )
            if (
                city.source_url.scheme != "https"
                or city.source_url.username is not None
                or city.source_url.password is not None
            ):
                raise ValueError(
                    "Ссылка на утверждённые условия должна быть HTTPS без учётных данных."
                )
            names.update(city_names)
        return self
