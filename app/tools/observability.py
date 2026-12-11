import logging
from collections import OrderedDict
from hashlib import sha256
from time import monotonic
from uuid import uuid4
from collections.abc import Awaitable, Callable
from time import perf_counter

from app.config import settings
from app.repositories.base import RepositoryResult
from app.services.logging import log_event
from app.shop_context import for_shop

logger = logging.getLogger("app.tools")

_cache_generation: int = 0
_shop_cache_generations: dict[str, int] = {}
_public_cache: OrderedDict[tuple[str, bytes], tuple[float, str]] = OrderedDict()
_MAX_CACHED_RESPONSE_CHARS = 32_768


def clear_public_tool_cache() -> None:
    global _cache_generation
    shop_id = for_shop("", lambda shop: shop.config.id)
    if shop_id:
        _shop_cache_generations[shop_id] = _shop_cache_generations.get(shop_id, 0) + 1
        for key in [key for key in _public_cache if key[0] == shop_id]:
            del _public_cache[key]
        return
    _cache_generation += 1
    _public_cache.clear()
    _shop_cache_generations.clear()


async def run_tool(
    tool_name: str,
    operation: Callable[[], Awaitable[RepositoryResult]],
    *,
    cache_args: tuple[str, ...] | None = None,
) -> str:
    """Log tool lifecycle metadata without logging tool arguments or returned content."""
    started = perf_counter()
    span_id: str = uuid4().hex[:16]
    shop_id = for_shop("", lambda shop: shop.config.id)
    generation = (_cache_generation, _shop_cache_generations.get(shop_id, 0))
    ttl = settings.tool_cache_ttl_seconds
    key: tuple[str, bytes] | None = (
        (shop_id, sha256(repr((tool_name, cache_args)).encode()).digest())
        if cache_args is not None and ttl > 0 else None
    )
    log_event(logger, logging.INFO, "tool.started", tool=tool_name, span_id=span_id)
    if key is not None:
        cached: tuple[float, str] | None = _public_cache.pop(key, None)
        if cached is not None and cached[0] > monotonic():
            _public_cache[key] = cached
            log_event(logger, logging.INFO, "tool.cache_hit", tool=tool_name, span_id=span_id,
                      duration_ms=round((perf_counter() - started) * 1000, 2))
            return cached[1]
    try:
        result = await operation()
        duration_ms = round((perf_counter() - started) * 1000, 2)
        if not result.configured:
            log_event(logger, logging.WARNING, "tool.source_not_configured",
                      tool=tool_name, span_id=span_id, duration_ms=duration_ms)
            return result.message
        log_event(logger, logging.INFO, "tool.completed", tool=tool_name, span_id=span_id,
                  configured=True, duration_ms=duration_ms)
        response: str = str(result.data)
        if (
            key is not None
            and generation == (_cache_generation, _shop_cache_generations.get(shop_id, 0))
            and len(response) <= _MAX_CACHED_RESPONSE_CHARS
        ):
            _public_cache[key] = (monotonic() + ttl, response)
            while len(_public_cache) > settings.tool_cache_max_entries:
                _public_cache.popitem(last=False)
        return response
    except Exception as exc:
        log_event(logger, logging.ERROR, "tool.failed", tool=tool_name, span_id=span_id,
                  duration_ms=round((perf_counter() - started) * 1000, 2),
                  error_type=type(exc).__name__)
        raise
