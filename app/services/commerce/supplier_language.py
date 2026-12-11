"""Deployment-level language settings for supplier chat."""

from importlib.resources import files
from pathlib import Path
from typing import Annotated, Pattern
import tomllib

from pydantic import BaseModel, ConfigDict, Field

from app.config import settings


ReplyText = Annotated[str, Field(min_length=1, max_length=1200)]


class SupplierPatterns(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    delivery: Pattern[str]
    pickup: Pattern[str]
    regional: Pattern[str]
    business: Pattern[str]
    individual: Pattern[str]
    payment: Pattern[str]
    returns: Pattern[str]
    returns_in_policy_question: Pattern[str]

    def matches_policy(self, text: str) -> bool:
        return any(
            pattern.search(text)
            for pattern in (
                self.delivery,
                self.pickup,
                self.payment,
                self.returns,
                self.regional,
            )
        )


class SupplierReplies(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    checkout: ReplyText
    details: ReplyText
    ask_city: ReplyText
    ask_buyer: ReplyText
    unknown_buyer_tariff: ReplyText
    missing_policy: ReplyText


class SupplierLanguage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    patterns: SupplierPatterns
    answers: SupplierReplies


def load_supplier_language(overrides: Path | None = None) -> SupplierLanguage:
    resource = files("app.services.commerce").joinpath("supplier_language.toml")
    defaults = tomllib.loads(resource.read_text(encoding="utf-8"))
    if overrides is not None:
        custom = tomllib.loads(overrides.read_text(encoding="utf-8"))
        for section, values in custom.items():
            current = defaults.get(section)
            defaults[section] = (
                {**current, **values}
                if isinstance(current, dict) and isinstance(values, dict)
                else values
            )
    return SupplierLanguage.model_validate(defaults)


supplier_language = load_supplier_language(settings.supplier_chat_language_file)
