import pytest

from app.config import settings
from app.services.runtime.capacity import rate_limit as rate_limit_module
from app.services.runtime.capacity.rate_limit import InMemoryRateLimiter


async def test_rate_limiter_does_not_evict_active_clients_when_client_table_is_full(monkeypatch):
    monkeypatch.setattr(settings, "api_rate_limit_max_clients", 1)
    monkeypatch.setattr(settings, "api_rate_limit_max_requests", 1)
    limiter = InMemoryRateLimiter()

    assert await limiter.check("client-a") == (True, 0)
    assert (await limiter.check("client-b"))[0] is False
    assert (await limiter.check("client-a"))[0] is False
    assert list(limiter._requests) == ["client-a"]


async def test_full_client_table_retries_when_first_slot_opens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "api_rate_limit_max_clients", 2)
    monkeypatch.setattr(settings, "api_rate_limit_window_seconds", 60)
    monkeypatch.setattr(settings, "api_rate_limit_max_requests", 2)
    now: float = 950.0
    monkeypatch.setattr(rate_limit_module, "monotonic", lambda: now)
    limiter: InMemoryRateLimiter = InMemoryRateLimiter()
    assert await limiter.check("client-a") == (True, 0)
    now = 955.0
    assert await limiter.check("client-b") == (True, 0)
    now = 990.0
    assert await limiter.check("client-a") == (True, 0)
    now = 1000.0
    assert await limiter.check("client-c") == (False, 15)
    now = 1015.0
    assert await limiter.check("client-c") == (True, 0)
    assert await limiter.check("client-b") == (False, 35)


async def test_workers_share_postgres_request_window(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    from hashlib import sha256
    import os
    from uuid import uuid4

    from sqlalchemy import text

    from app.services.runtime.capacity.rate_limit import PostgresRateLimiter
    from app.storage.database import create_database, initialize_database

    url: str = os.getenv("TEST_POSTGRES_URL", "")
    if not url:
        pytest.skip("Requires a disposable TEST_POSTGRES_URL")
    first_sessions, first_engine = create_database(url)
    second_sessions, second_engine = create_database(url)
    workers = (PostgresRateLimiter(first_sessions), PostgresRateLimiter(second_sessions))
    key: str = uuid4().hex
    monkeypatch.setattr(settings, "api_rate_limit_max_requests", 3)
    monkeypatch.setattr(settings, "api_rate_limit_window_seconds", 60)
    try:
        await initialize_database(first_engine, url)
        results = await asyncio.gather(*(workers[i % 2].check(key) for i in range(20)))
        assert sum(allowed for allowed, _ in results) == 3
        assert all(0 < delay <= 60 for allowed, delay in results if not allowed)
        async with first_sessions.begin() as session:
            await session.execute(
                text("UPDATE ai_rate_windows SET accepted = ARRAY[clock_timestamp() - interval '61 seconds'] WHERE client_hash = :key"),
                {"key": sha256(key.encode()).digest()},
            )
        assert await workers[1].check(key) == (True, 0)
    finally:
        await first_engine.dispose()
        await second_engine.dispose()
