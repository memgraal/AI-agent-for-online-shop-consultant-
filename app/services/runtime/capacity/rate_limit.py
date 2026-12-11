"""Bounded, process-local rate limiter for development and single-worker deployments."""

import asyncio
from collections import OrderedDict, deque
from hashlib import sha256
from math import ceil
from time import monotonic

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings


class InMemoryRateLimiter:
    def __init__(self) -> None:
        self._requests: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock: asyncio.Lock = asyncio.Lock()

    async def check(self, client_key: str) -> tuple[bool, int]:
        """Return whether a request is allowed and the retry delay in seconds."""
        async with self._lock:
            now: float = monotonic()
            window: float = float(settings.api_rate_limit_window_seconds)
            queue: deque[float] | None = self._requests.get(client_key)
            if queue is None:
                self._prune_stale_clients(now, window)
                if len(self._requests) >= settings.api_rate_limit_max_clients:
                    oldest_queue: deque[float] = next(iter(self._requests.values()))
                    return False, max(1, ceil(oldest_queue[-1] + window - now))
                queue = deque()
                self._requests[client_key] = queue
            while queue and queue[0] <= now - window:
                queue.popleft()
            if len(queue) >= settings.api_rate_limit_max_requests:
                return False, max(1, ceil(queue[0] + window - now))
            queue.append(now)
            self._requests.move_to_end(client_key)
            return True, 0

    async def clear(self) -> None:
        """Clear counters, primarily for isolated tests and application shutdown."""
        async with self._lock:
            self._requests.clear()

    def _prune_stale_clients(self, now: float, window: float) -> None:
        while self._requests:
            if next(iter(self._requests.values()))[-1] > now - window:
                break
            self._requests.popitem(last=False)


class RateLimiterUnavailable(RuntimeError):
    """The shared request counter is temporarily unavailable."""


class PostgresRateLimiter:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions: async_sessionmaker[AsyncSession] = sessions

    async def check(self, client_key: str) -> tuple[bool, int]:
        try:
            async with asyncio.timeout(settings.rate_limit_db_timeout_seconds), self._sessions.begin() as session:
                result = await session.execute(
                    text("SELECT ai_check_rate_limit(:client, :window, :requests, :clients)"),
                    {
                        "client": sha256(client_key.encode()).digest(),
                        "window": settings.api_rate_limit_window_seconds,
                        "requests": settings.api_rate_limit_max_requests,
                        "clients": settings.api_rate_limit_max_clients,
                    },
                )
                retry_after: int = result.scalar_one()
        except (SQLAlchemyError, OSError, TimeoutError) as exc:
            raise RateLimiterUnavailable("Сервис временно недоступен.") from exc
        return retry_after == 0, retry_after


rate_limiter = InMemoryRateLimiter()
