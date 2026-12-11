from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

PromptRole = Literal[
    "customer", "admin", "faq_analysis", "product_seo", "attribute_normalization"
]
PromptText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=30_000)
]
CatalogTerm = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=2, max_length=80)
]
ClassificationLabel = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]
ClassificationDescription = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
]
ClassificationChoices = Annotated[
    dict[ClassificationLabel, ClassificationDescription], Field(min_length=1, max_length=50)
]


class ProductClassificationOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    categories: ClassificationChoices
    product_types: ClassificationChoices
    purposes: ClassificationChoices


class ShopPromptProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=200)
    specialization: str = Field(min_length=1, max_length=1_000)
    assortment: str = Field(default="", max_length=4_000)
    catalog_terms: list[CatalogTerm] = Field(default_factory=list, max_length=50)
    product_classification: ProductClassificationOptions | None = Field(
        default=None, exclude_if=lambda options: options is None
    )


class PromptFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer: PromptText
    admin: PromptText
    faq_analysis: PromptText
    product_seo: PromptText
    attribute_normalization: PromptText


class PromptSettingsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile: ShopPromptProfile | None = None
    prompts: PromptFields


class PromptSettingsUpdate(PromptSettingsInput):
    revision: int = Field(ge=1)


class PromptRoleUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision: int = Field(ge=1)
    text: PromptText | None


class PromptProfileUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision: int = Field(ge=1)
    profile: ShopPromptProfile | None


class PromptSettingsSnapshot(PromptSettingsInput):
    revision: int = Field(ge=1)
    updated_at: datetime
    shop_id: str | None = None


class PromptRoleSnapshot(BaseModel):
    role: PromptRole
    text: PromptText
    revision: int
    updated_at: datetime
    shop_id: str | None = None
