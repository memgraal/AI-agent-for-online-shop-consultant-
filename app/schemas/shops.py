from typing import Annotated
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from app.schemas.commerce.orders import DiscountCeiling


ShopId = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")]
ShopKey = Annotated[SecretStr, Field(min_length=32)]
DatabaseAddress = tuple[str, int, str]


def database_address(value: SecretStr) -> DatabaseAddress:
    try:
        url = make_url(value.get_secret_value())
        host, port, name = url.host, url.port, url.database
    except (ArgumentError, ValueError):
        raise ValueError("Invalid PostgreSQL connection URL.") from None
    if url.drivername != "postgresql+asyncpg" or not host or not name:
        raise ValueError("Use postgresql+asyncpg with a hostname and database name.")
    if {"host", "hostaddr", "port", "dbname", "database", "service"}.intersection(
        url.query
    ):
        raise ValueError(
            "Set the database address in the URL, without query overrides."
        )
    return host.lower().rstrip("."), port or 5432, name


class ShopConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    id: ShopId
    origins: tuple[str, ...] = Field(min_length=1)
    agent_database_url: SecretStr
    store_database_url: SecretStr | None = None
    faq_database_url: SecretStr | None = None
    admin_api_key: ShopKey
    storefront_api_key: ShopKey | None = None
    operator_api_key: ShopKey | None = None
    catalog_public_url: str = ""
    knowledge_url_hosts: str = ""
    storefront_quote_url: str = ""
    storefront_quote_key: SecretStr | None = None
    max_order_discount_percent: DiscountCeiling | None = None

    @field_validator("origins")
    @classmethod
    def validate_origins(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        origins = tuple(value.rstrip("/") for value in values)
        for origin in origins:
            parts = urlsplit(origin)
            if (
                parts.scheme not in {"http", "https"}
                or not parts.hostname
                or parts.username is not None
                or origin != f"{parts.scheme}://{parts.netloc}"
                or any(char.isspace() for char in origin)
            ):
                raise ValueError(
                    "Use exact HTTP(S) origins without a path or wildcard."
                )
            if "*" in parts.netloc:
                raise ValueError("Wildcard origins are unsupported.")
        return origins

    @field_validator("agent_database_url", "store_database_url", "faq_database_url")
    @classmethod
    def validate_database_url(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None:
            database_address(value)
        return value
