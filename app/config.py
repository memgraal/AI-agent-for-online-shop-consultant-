from decimal import Decimal
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.enums import LLMProvider
from app.schemas.commerce.orders import DiscountCeiling
from app.schemas.shops import ShopConfig, database_address


class Settings(BaseSettings):
    app_env: Literal["development", "production"] = "development"
    # Runtime assistant content is persisted here when configured. Secrets and
    # provider credentials remain environment/secret-manager configuration.
    database_url: str = Field(
        default="", validation_alias=AliasChoices("AGENT_DATABASE_URL", "DATABASE_URL"),
    )
    # Read-only connections to business data are deliberately separate from
    # the assistant's writable runtime database.
    store_database_url: str = ""
    faq_database_url: str = ""
    shops: list[ShopConfig] = Field(default_factory=list)
    database_pool_size: int = Field(default=5, ge=1, le=100)
    database_max_overflow: int = Field(default=10, ge=0, le=100)
    shop_startup_wait_seconds: float = Field(default=2, gt=0, le=30)
    shop_health_interval_seconds: float = Field(default=5, gt=0, le=60)
    chat_turn_timeout_seconds: float = Field(default=7, gt=0, le=7)
    # Chat model settings (LLM_*): used by customer and admin conversations.
    llm_provider: LLMProvider = LLMProvider.OPENAI
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str | None = None
    llm_timeout_seconds: float = 20.0
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_retries: int = Field(default=1, ge=0, le=5)
    llm_max_concurrent_requests: int = Field(default=64, ge=1, le=10_000)
    llm_queue_timeout_seconds: float = Field(default=5.0, ge=0.1, le=120.0)
    # TypeSafe JEv classifier settings (JEV_LLM_*): independent from chat credentials.
    jev_llm_api_key: str = ""
    jev_llm_model: str = "typesafe/jev-1.14"
    jev_llm_base_url: str = "https://routerai.ru/api"
    faq_classification_timeout_seconds: float = Field(default=6, gt=0, le=60)
    faq_generation_timeout_seconds: float = Field(default=8, gt=0, le=60)
    llm_max_output_tokens: int = Field(default=1200, ge=100, le=8192)
    llm_quick_max_output_tokens: int = Field(default=400, ge=50, le=4096)
    admin_api_key: str = ""
    storefront_api_key: str = ""
    operator_api_key: str = ""
    storefront_quote_url: str = ""
    storefront_quote_key: str = ""
    storefront_quote_socket_timeout_seconds: float = Field(default=5, gt=0, le=60)
    storefront_quote_timeout_seconds: float = Field(default=6, gt=0, le=120)
    storefront_quote_max_response_bytes: int = Field(default=65_536, ge=1, le=1_048_576)
    max_order_discount_percent: DiscountCeiling = Decimal("30")
    supplier_chat_language_file: Path | None = None
    agent_recursion_limit: int = Field(default=12, ge=2, le=50)
    agent_max_llm_calls: int = Field(default=6, ge=1, le=10)
    chat_context_max_messages: int = Field(default=20, ge=2, le=40)
    chat_max_context_tokens: int = Field(default=16000, ge=256, le=32000)
    chat_max_sessions: int = Field(default=10000, ge=100, le=1_000_000)
    chat_session_ttl_seconds: int = Field(default=86_400, ge=1, le=2_592_000)
    chat_analytics_retention_days: int = Field(default=30, ge=1, le=365)
    knowledge_url_hosts: str = ""
    catalog_public_url: str = ""
    catalog_overview_limit: int = Field(default=5, ge=1, le=25)
    catalog_search_limit: int = Field(default=8, ge=1, le=25)
    catalog_compare_limit: int = Field(default=20, ge=1, le=25)
    catalog_lookup_timeout_seconds: float = Field(default=2.0, gt=0, le=7)
    tool_cache_ttl_seconds: float = Field(default=15, ge=0, le=300)
    tool_cache_max_entries: int = Field(default=256, ge=1, le=10_000)
    knowledge_download_timeout_seconds: float = Field(default=10, gt=0, le=60)
    knowledge_import_timeout_seconds: float = Field(default=12, gt=0, le=120)
    knowledge_max_upload_bytes: int = Field(default=10_485_760, ge=1024, le=104_857_600)
    knowledge_max_text_chars: int = Field(default=200_000, ge=1000, le=2_000_000)
    knowledge_max_pdf_pages: int = Field(default=500, ge=1, le=10_000)
    knowledge_max_documents: int = Field(default=5000, ge=1, le=1_000_000)
    knowledge_max_chunks: int = Field(default=10_000, ge=1, le=1_000_000)
    knowledge_max_indexed_chars: int = Field(default=10_000_000, ge=1000, le=1_000_000_000)
    knowledge_embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    knowledge_semantic_search: bool = True
    operator_queue_max_items: int = Field(default=1000, ge=1, le=100_000)
    operator_queue_ttl_seconds: int = Field(default=86_400, ge=60, le=2_592_000)
    api_rate_limit_max_requests: int = Field(default=120, ge=1, le=100_000)
    api_rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    api_rate_limit_max_clients: int = Field(default=10_000, ge=10, le=1_000_000)
    rate_limit_db_timeout_seconds: float = Field(default=2, gt=0, le=7)
    api_max_message_bytes: int = Field(default=6_291_456, ge=1024, le=16_777_216)
    api_max_active_request_bodies: int = Field(default=128, ge=1, le=10_000)
    api_request_body_memory_bytes: int = Field(default=67_108_864, ge=1024, le=1_073_741_824)
    api_request_body_timeout_seconds: float = Field(default=60, gt=0, le=600)
    api_websocket_max_connections_per_client: int = Field(default=8, ge=1, le=10_000)
    api_websocket_max_connections_per_worker: int = Field(default=128, ge=1, le=100_000)
    api_websocket_idle_timeout_seconds: float = Field(default=60, gt=0, le=3600)
    api_websocket_max_queue: int = Field(default=4, ge=1, le=128)
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    allowed_origins: str = ""
    log_level: str = "INFO"
    log_file: str = "logs/sss-ai.log"
    log_format: str = "json"
    log_max_bytes: int = 10_485_760
    log_backup_count: int = 5
    metrics_api_key: str = Field(default="", repr=False)

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", populate_by_name=True,
        hide_input_in_errors=True,
    )

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip().rstrip("/") for origin in self.allowed_origins.split(",") if origin.strip()]

    @property
    def allows_any_origin(self) -> bool:
        return "*" in self.cors_origins


settings = Settings()


def validate_security_configuration(config: Settings = settings) -> None:
    """Fail fast when an enabled administrative key is trivially guessable."""
    if config.admin_api_key and len(config.admin_api_key) < 32:
        raise RuntimeError("ADMIN_API_KEY must contain at least 32 characters.")
    if config.operator_api_key and (
        len(config.operator_api_key) < 32 or config.operator_api_key in (config.admin_api_key, config.storefront_api_key)
    ):
        raise RuntimeError("OPERATOR_API_KEY must be distinct and contain at least 32 characters.")


def validate_production_configuration(config: Settings) -> None:
    if config.app_env != "production":
        return

    if config.shops:
        origins = [origin for shop in config.shops for origin in shop.origins]
    else:
        try:
            database_address(SecretStr(config.database_url.strip()))
        except ValueError:
            raise RuntimeError("Production requires a PostgreSQL AGENT_DATABASE_URL.") from None
        if len(config.admin_api_key.strip()) < 32:
            raise RuntimeError("Production requires an ADMIN_API_KEY of at least 32 characters.")
        if config.storefront_api_key and (
            len(config.storefront_api_key.strip()) < 32 or config.storefront_api_key == config.admin_api_key
        ):
            raise RuntimeError("STOREFRONT_API_KEY must be distinct and contain at least 32 characters.")
        origins = config.cors_origins

    if not origins or not all(_https_origin(origin) for origin in origins):
        raise RuntimeError("Production requires exact HTTPS origins for every storefront.")
    transport = (
        (config.llm_base_url or "").strip()
        if config.llm_provider == LLMProvider.OPENAI_COMPATIBLE else config.llm_api_key.strip()
    )
    model = config.llm_model.strip()
    if not model or not transport:
        raise RuntimeError("Production requires a configured chat model provider.")
    if config.llm_provider == LLMProvider.YANDEX and not model.startswith("gpt://"):
        raise RuntimeError("Yandex AI Studio requires a gpt:// model URI in LLM_MODEL.")
    if not all(value.strip() for value in (
        config.jev_llm_api_key, config.jev_llm_model, config.jev_llm_base_url,
    )):
        raise RuntimeError("Production requires a configured JEv provider.")


def _https_origin(origin: str) -> bool:
    try:
        parsed = urlsplit(origin)
        return (
            parsed.scheme == "https" and bool(parsed.hostname) and parsed.username is None
            and parsed.password is None and parsed.port != 0 and "*" not in parsed.netloc
            and origin == f"https://{parsed.netloc}" and not any(char.isspace() for char in origin)
        )
    except ValueError:
        return False
