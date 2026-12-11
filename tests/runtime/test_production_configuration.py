import pytest

from app.config import Settings, validate_production_configuration
from app.schemas.shops import ShopConfig


def production_settings(**overrides: str) -> Settings:
    values = {
        "app_env": "production",
        "database_url": "postgresql+asyncpg://test@localhost/agent",
        "allowed_origins": "https://shop.example.test",
        "admin_api_key": "test-key-" + "0" * 24,
        "llm_api_key": "synthetic-chat-key",
        "jev_llm_api_key": "synthetic-jev-key",
        **overrides,
    }
    return Settings.model_construct().model_copy(update=values)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"database_url": ""}, "AGENT_DATABASE_URL"),
        ({"allowed_origins": "*"}, "HTTPS origins"),
        ({"allowed_origins": "http://localhost:3000"}, "HTTPS origins"),
        ({"allowed_origins": "https://shop.example.test/path"}, "HTTPS origins"),
        ({"allowed_origins": "https://shop.example.test:invalid"}, "HTTPS origins"),
        ({"admin_api_key": "weak"}, "ADMIN_API_KEY"),
        ({"llm_api_key": ""}, "chat model"),
        ({"jev_llm_api_key": ""}, "JEv provider"),
    ],
)
def test_production_rejects_incomplete_configuration(
    overrides: dict[str, str], error: str
) -> None:
    with pytest.raises(RuntimeError, match=error):
        validate_production_configuration(production_settings(**overrides))


def test_development_can_start_without_external_integrations() -> None:
    validate_production_configuration(
        production_settings(
            app_env="development",
            database_url="",
            allowed_origins="*",
            admin_api_key="",
            llm_api_key="",
            jev_llm_api_key="",
        )
    )


def test_production_accepts_explicit_databases_origins_and_provider_settings() -> None:
    validate_production_configuration(production_settings())


def test_production_uses_shop_configuration_when_shops_are_registered() -> None:
    config = production_settings(database_url="", admin_api_key="", allowed_origins="")
    shop = ShopConfig.model_validate({
        "id": "alpha",
        "agent_database_url": "postgresql+asyncpg://test@localhost/alpha",
        "admin_api_key": "test-key-" + "0" * 24,
        "origins": ["https://alpha.example.test"],
    })
    config.shops = [shop]
    validate_production_configuration(config)

    config.shops = [shop.model_copy(update={"origins": ("http://alpha.example.test",)})]
    with pytest.raises(RuntimeError, match="HTTPS origins"):
        validate_production_configuration(config)
