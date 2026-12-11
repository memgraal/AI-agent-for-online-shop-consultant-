import asyncio
import hmac
import logging
import re
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import Depends, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.middleware.base import RequestResponseEndpoint
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

from app.api.router import router as api_router
from app.api.shared.auth import require_admin
from app.api.shared.request_limits import RequestBodyLimit
from app.api.shared.shop_routing import ShopRouting
from app.api.shared.contracts import (
    ADMIN_KEY_HEADER, CHAT_PREFIX, CUSTOMER_ID_HEADER, OPERATOR_KEY_HEADER,
    SHOP_ID_HEADER, STOREFRONT_KEY_HEADER, matches_prefix,
)
from app.api.shared.documentation import API_DESCRIPTION, TAGS_METADATA
from app.config import settings, validate_production_configuration, validate_security_configuration
from app.services.logging import close_logging, configure_logging, log_event, request_id_context
from app.services.metrics import render as render_metrics
from app.services.runtime.capacity.rate_limit import PostgresRateLimiter, RateLimiterUnavailable, rate_limiter
from app.services.runtime.configuration.content_controls import content_controls
from app.services.runtime.configuration.agent_settings import agent_settings
from app.repositories.knowledge import knowledge_repository
from app.repositories.analytics import analytics_repository
from app.schemas.system import HealthResponse, LivenessResponse, ReadinessChecks, ReadinessResponse
from app.services.conversation.operator_handoff import operator_handoff_queue
from app.services.conversation.conversations import conversation_store
from app.services.runtime.shops import Shops
from app.shop_context import current_shop, for_shop
from app.storage.database import close_database, create_database, create_database_probe, initialize_database
from app.tools.customer import catalog
from app.tools.observability import clear_public_tool_cache

configure_logging()

logger = logging.getLogger("app.http")
shops = Shops(settings.shops)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    validate_production_configuration(settings)
    if not shops.configs:
        validate_security_configuration()
    clear_public_tool_cache()
    async with AsyncExitStack() as resources:
        resources.callback(close_logging)
        database_status = "not_configured"

        if shops.configs:
            await shops.open(resources)
            database_status = "ok" if len(shops.healthy) == len(shops.configs) else "degraded"
            log_event(logger, logging.INFO, "application.started", database=database_status)
            try:
                yield
            finally:
                log_event(logger, logging.INFO, "application.stopping")
            return

        agent_database_url = settings.database_url.strip()
        if agent_database_url:
            session_factory, engine = create_database(agent_database_url)
            resources.push_async_callback(close_database, engine)

            await initialize_database(engine, agent_database_url)
            app.state.rate_limiter = PostgresRateLimiter(session_factory)
            resources.callback(delattr, app.state, "rate_limiter")
            await content_controls.initialize(session_factory)
            resources.callback(setattr, content_controls, "sessions", None)
            await agent_settings.initialize(session_factory)
            resources.callback(setattr, agent_settings, "prompt_sessions", None)
            knowledge_repository.configure_documents(session_factory)
            resources.callback(knowledge_repository.configure_documents, None)
            operator_handoff_queue.configure(session_factory)
            resources.callback(operator_handoff_queue.configure, None)
            analytics_repository.configure(session_factory)
            resources.callback(analytics_repository.configure, None)
            turn_sessions, turn_engine = create_database(agent_database_url)
            resources.push_async_callback(close_database, turn_engine)
            conversation_store.configure(session_factory, turn_sessions)
            resources.callback(conversation_store.configure, None)
            conversation_store.schedule_retention(resources)

            app.state.session_factory = session_factory
            resources.callback(delattr, app.state, "session_factory")
            probe = create_database_probe(agent_database_url)
            resources.push_async_callback(close_database, probe)
            app.state.database_engine = probe
            resources.callback(delattr, app.state, "database_engine")
            database_status = "ok"

        if settings.store_database_url.strip():
            store_session_factory, store_engine = create_database(settings.store_database_url)
            resources.push_async_callback(close_database, store_engine)
            catalog.configure(store_session_factory)
            resources.callback(catalog.configure, None)

            app.state.store_database_engine = store_engine

        if settings.faq_database_url.strip():
            faq_session_factory, faq_engine = create_database(settings.faq_database_url)
            resources.push_async_callback(close_database, faq_engine)
            knowledge_repository.configure_faq(faq_session_factory)
            resources.callback(knowledge_repository.configure_faq, None)
            app.state.faq_database_engine = faq_engine

        log_event(logger, logging.INFO, "application.started", database=database_status)

        try:
            yield
        finally:
            log_event(logger, logging.INFO, "application.stopping")


app = FastAPI(
    title="SSS AI Assistant",
    version="0.2.0",
    description=API_DESCRIPTION,
    openapi_tags=TAGS_METADATA,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(shops.origins) if shops.configs else (
        [] if settings.allows_any_origin else settings.cors_origins
    ),
    allow_origin_regex=".*" if not shops.configs and settings.allows_any_origin else None,
    allow_credentials=True,
    allow_methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=[
        "Authorization", "Content-Type", ADMIN_KEY_HEADER, "X-Request-ID",
        SHOP_ID_HEADER, STOREFRONT_KEY_HEADER, CUSTOMER_ID_HEADER, OPERATOR_KEY_HEADER,
    ],
)


app.add_middleware(RequestBodyLimit)


@app.middleware("http")
async def enforce_browser_origin(
    request: Request,
    call_next: RequestResponseEndpoint,
) -> Response:
    origin = request.headers.get("origin")

    if matches_prefix(request.url.path, CHAT_PREFIX) and not origin:
        return JSONResponse(status_code=403, content={"detail": "Origin header is required."})
    
    allowed = origin is None or (
        origin.rstrip("/") in shops.origins if shops.configs else
        settings.allows_any_origin or origin.rstrip("/") in settings.cors_origins
    )
    if not allowed:
        return JSONResponse(status_code=403, content={"detail": "Origin is not allowed."})
    
    return await call_next(request)


@app.middleware("http")
async def enforce_rate_limit(
    request: Request,
    call_next: RequestResponseEndpoint,
) -> Response:
    if request.url.path in {"/live", "/health", "/ready", "/internal/metrics", "/openapi.json", "/docs", "/redoc"}:
        return await call_next(request)
    client_key = request.client.host if request.client else "unknown"
    limiter = for_shop(getattr(request.app.state, "rate_limiter", rate_limiter), lambda shop: shop.rate_limiter)
    try:
        allowed, retry_after = await limiter.check(client_key)
    except RateLimiterUnavailable as exc:
        return JSONResponse(status_code=503, content={"detail": str(exc)}, headers={"Retry-After": "1"})
    if not allowed:
        return JSONResponse(
            status_code=429,
            content={"detail": "Слишком много запросов. Повторите позже."},
            headers={"Retry-After": str(retry_after)},
        )
    return await call_next(request)

app.include_router(api_router)


@app.middleware("http")
async def request_logging_middleware(
    request: Request,
    call_next: RequestResponseEndpoint,
) -> Response:
    supplied_id = request.headers.get("X-Request-ID", "")
    request_id = supplied_id if re.fullmatch(r"[A-Za-z0-9._-]{1,64}", supplied_id) else str(uuid4())
    token = request_id_context.set(request_id)
    started = perf_counter()
    try:
        response = await call_next(request)
        duration_ms = round((perf_counter() - started) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        log_event(logger, logging.INFO, "http.request_completed", method=request.method,
                  path=getattr(request.scope.get("route"), "path", "unmatched"),
                  status_code=response.status_code,
                  duration_ms=duration_ms)
        return response
    except Exception as exc:
        log_event(logger, logging.ERROR, "http.request_failed", method=request.method,
                  path=getattr(request.scope.get("route"), "path", "unmatched"),
                  duration_ms=round((perf_counter() - started) * 1000, 2),
                  error_type=type(exc).__name__)
        raise
    finally:
        request_id_context.reset(token)


@app.get("/live", tags=["system"], summary="Проверить, отвечает ли процесс")
async def liveness() -> LivenessResponse:
    return LivenessResponse()


@app.get("/internal/metrics", include_in_schema=False)
async def metrics(request: Request) -> PlainTextResponse:
    key = settings.metrics_api_key
    if len(key) < 32 or not hmac.compare_digest(
        request.headers.get("authorization", "").encode(), f"Bearer {key}".encode()
    ):
        return PlainTextResponse(status_code=404, content="")
    return PlainTextResponse(render_metrics(len(shops.healthy), len(shops.configs)))


@app.get(
    "/health",
    tags=["system"],
    summary="Проверить состояние сервиса и баз агента",
    description=(
        "Проверяет подключение к настроенным базам агента. "
        "При недоступности части магазинов возвращает 200 с `database: degraded`. "
        "При запуске без базы возвращает 200 с `database: not_configured`."
    ),
    response_model=HealthResponse,
    responses={
        403: {"description": "Указанный Origin не разрешён."},
        503: {
            "model": HealthResponse,
            "description": "База агента не инициализирована или недоступна.",
        },
    },
)
async def health() -> HealthResponse | JSONResponse:
    log_event(logger, logging.DEBUG, "health.checked")
    if shops.configs:
        if shops.healthy:
            database_state = "ok" if len(shops.healthy) == len(shops.configs) else "degraded"
            return HealthResponse(status="ok", database=database_state)
        return JSONResponse(
            status_code=503,
            content=HealthResponse(status="error", database="unavailable").model_dump(),
        )
    if not settings.database_url.strip():
        return HealthResponse(status="ok", database="not_configured")

    default_engine: AsyncEngine | None = getattr(app.state, "database_engine", None)
    if default_engine is None:
        return JSONResponse(
            status_code=503,
            content=HealthResponse(
                status="error",
                database="not_initialized",
            ).model_dump(),
        )
    try:
        async with asyncio.timeout(2):
            async with default_engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
    except (SQLAlchemyError, OSError, TimeoutError) as exc:
        log_event(logger, logging.ERROR, "database.health_check_failed", error_type=type(exc).__name__)
        return JSONResponse(
            status_code=503,
            content=HealthResponse(
                status="error",
                database="unavailable",
            ).model_dump(),
        )
    return HealthResponse(status="ok", database="ok")


@app.get(
    "/api/admin/assistant/health",
    tags=["system"],
    dependencies=[Depends(require_admin)],
    response_model=HealthResponse,
    summary="Проверить БД магазина по ключу администратора",
    responses={503: {"description": "База выбранного магазина недоступна."}},
)
async def shop_health() -> HealthResponse | JSONResponse:
    if current_shop.get() is not None:
        return HealthResponse(status="ok", database="ok")
    return await health()


def _provider_configured(provider: str, model: str, api_key: str, base_url: str | None) -> bool:
    if not model.strip():
        return False
    if provider == "openai-compatible":
        return bool(base_url and base_url.strip())
    return bool(api_key.strip())


@app.get(
    "/ready",
    tags=["system"],
    summary="Проверить готовность конфигурации",
    description=(
        "Проверяет настройки провайдера чата, JEv, административного доступа "
        "и доступность настроенной базы агента. В многомагазинном режиме достаточно доступности одного магазина. "
        "Вызовы к моделям здесь не выполняются."
    ),
    response_model=ReadinessResponse,
    responses={
        403: {"description": "Указанный Origin не разрешён."},
        503: {
            "model": ReadinessResponse,
            "description": "Конфигурация неполная или недоступна база агента.",
        },
    },
)
async def readiness(response: Response) -> ReadinessResponse:
    """Report whether required AI provider and administrative settings exist."""
    runtimes = [shops.runtimes[shop_id].agent_settings.get().settings for shop_id in shops.healthy] if shops.configs else [
        agent_settings.get().settings,
    ]
    checks = ReadinessChecks(
        chat_provider=bool(runtimes) and all(
            _provider_configured(runtime.llm_provider, runtime.llm_model, settings.llm_api_key, runtime.llm_base_url)
            for runtime in runtimes
        ),
        jev_provider=bool(
            settings.jev_llm_api_key.strip()
            and settings.jev_llm_model.strip()
            and settings.jev_llm_base_url.strip()
        ),
        admin_auth=bool(runtimes) if shops.configs else bool(settings.admin_api_key.strip()),
    )
    ready = checks.chat_provider and checks.jev_provider and checks.admin_auth
    if ready and not shops.configs and settings.database_url.strip():
        database_health = await health()
        ready = isinstance(database_health, HealthResponse) and database_health.database == "ok"
    response.status_code = 200 if ready else 503
    return ReadinessResponse(
        status="ready" if ready else "not_ready",
        checks=checks,
    )


app.add_middleware(ShopRouting, get_shops=lambda: shops)
