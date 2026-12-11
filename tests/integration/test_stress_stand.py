"""Opt-in loopback stress test against disposable PostgreSQL databases."""

import asyncio
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from math import ceil
import os
import re
import socket
from time import perf_counter

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncConnection
import uvicorn

from app import main
from app.agents import customer
from app.agents import common as graph_runtime
from app.schemas.shops import ShopConfig
from app.services.runtime.capacity.model_capacity import ModelCapacityLimiter
from app.services.runtime.shops import Shops
from app.storage.database import create_database
from tests.integration.test_multishop import (
    _ToolChoosingModel,
    _config,
    _databases,
    _seed_catalog,
    _seed_faq,
)

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LOCAL_STRESS") != "1",
    reason="Requires a disposable PostgreSQL instance and loopback sockets",
)
_CHAT = "/api/chat"
_KNOWLEDGE = "/api/admin/assistant/knowledge/documents"


@dataclass(frozen=True)
class Sample:
    status: int
    answer: str
    seconds: float


@asynccontextmanager
async def run_api() -> AsyncIterator[httpx.AsyncClient]:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port: int = listener.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(main.app, access_log=False, log_level="error")
        )
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(15):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("The test API did not start.")
                    await asyncio.sleep(0.025)
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}",
                trust_env=False,
                timeout=12,
                limits=httpx.Limits(max_connections=150, max_keepalive_connections=120),
            ) as client:
                yield client
        finally:
            server.should_exit = True
            await task


async def chat(
    client: httpx.AsyncClient, shop: ShopConfig, question: str = "hub"
) -> Sample:
    started = perf_counter()
    response = await client.post(
        _CHAT, headers={"Origin": shop.origins[0]}, json={"message": question}
    )
    answer: str = (
        response.json().get("answer", "") if response.status_code == 200 else ""
    )
    return Sample(response.status_code, answer, perf_counter() - started)


async def measure(
    client: httpx.AsyncClient, shops: tuple[ShopConfig, ShopConfig], concurrency: int
) -> None:
    gate = asyncio.Semaphore(concurrency)

    async def one(index: int) -> Sample:
        shop = shops[index % len(shops)]
        async with gate:
            question = "hub" if index % 4 < 2 else "Покажи категории"
            result = await chat(client, shop, question)
        if result.status == 200:
            assert f"hub-{shop.id}" in result.answer
            assert all(
                f"hub-{other.id}" not in result.answer
                for other in shops
                if other != shop
            )
        return result

    start = perf_counter()
    samples = await asyncio.gather(*(one(index) for index in range(4 * concurrency)))
    times = sorted(sample.seconds for sample in samples)
    statuses = Counter(sample.status for sample in samples)
    p95 = times[ceil(0.95 * len(times)) - 1]
    elapsed = perf_counter() - start
    print(
        f"stress concurrency={concurrency} requests={len(samples)} responses={dict(statuses)} "
        f"p95={p95:.3f}s max={times[-1]:.3f}s throughput={len(samples) / elapsed:.1f}rps",
        flush=True,
    )
    assert statuses == {200: len(samples)}
    assert p95 < main.settings.chat_turn_timeout_seconds


async def toggle_database(
    connection: AsyncConnection, name: str, *, enabled: bool
) -> None:
    assert re.fullmatch(r"multishop_[a-f0-9]{32}", name)
    await connection.execute(
        text(
            f'ALTER DATABASE "{name}" ALLOW_CONNECTIONS {"true" if enabled else "false"}'
        )
    )
    if not enabled:
        await connection.execute(
            text(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = :db"
            ),
            {"db": name},
        )


async def test_loopback_stress_and_database_failover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = make_url(os.environ["TEST_POSTGRES_URL"])
    assert base.host == "127.0.0.1" and base.database == "agent_supplier"
    monkeypatch.setattr(main.settings, "shop_startup_wait_seconds", 8)
    monkeypatch.setattr(main.settings, "api_rate_limit_max_requests", 10_000)
    monkeypatch.setattr(main.settings, "knowledge_semantic_search", False)
    monkeypatch.setattr(customer, "create_chat_model", _ToolChoosingModel)
    normal_invoke = _ToolChoosingModel.ainvoke
    model_started = asyncio.Event()

    async def delayed_model(
        model: _ToolChoosingModel, messages: list[BaseMessage], *, max_tokens: int
    ) -> AIMessage:
        if (
            isinstance(messages[-1], HumanMessage)
            and messages[-1].text == "Проверка задержки модели"
        ):
            model_started.set()
            await asyncio.sleep(10)
        return await normal_invoke(model, messages, max_tokens=max_tokens)

    monkeypatch.setattr(_ToolChoosingModel, "ainvoke", delayed_model)
    async with _databases(base) as urls:
        alpha, beta = (_config("alpha", *urls[:3]), _config("beta", *urls[3:]))
        registry = Shops([alpha, beta])
        monkeypatch.setattr(main, "shops", registry)
        await asyncio.gather(
            _seed_catalog(urls[1], alpha.id),
            _seed_catalog(urls[4], beta.id),
            _seed_faq(urls[2], alpha.id),
            _seed_faq(urls[5], beta.id),
        )
        async with run_api() as client:
            for shop in (alpha, beta):
                result = await client.post(
                    _KNOWLEDGE,
                    headers={"X-Admin-Key": shop.admin_api_key.get_secret_value()},
                    json={
                        "document_id": "guide",
                        "title": f"manual-{shop.id}",
                        "text": f"hub instructions {shop.id}",
                    },
                )
                assert result.status_code == 200, result.text
                assert (await chat(client, shop)).status == 200
            for concurrency in (20, 60, 120):
                await measure(client, (alpha, beta), concurrency)

            with monkeypatch.context() as fault:
                fault.setattr(main.settings, "chat_turn_timeout_seconds", 1.0)
                fault.setattr(
                    graph_runtime,
                    "model_capacity",
                    ModelCapacityLimiter(
                        max_concurrent_requests=1,
                        queue_timeout_seconds=0.1,
                    ),
                )
                delayed_task = asyncio.create_task(
                    client.post(
                        _CHAT + "/stream",
                        headers={"Origin": beta.origins[0]},
                        json={"message": "Проверка задержки модели"},
                    )
                )
                try:
                    await asyncio.wait_for(model_started.wait(), timeout=1.0)
                    overloaded, unaffected, sku_card = await asyncio.gather(
                        client.post(
                            _CHAT,
                            headers={"Origin": alpha.origins[0]},
                            json={"message": "hub"},
                        ),
                        chat(client, alpha, "Покажи категории"),
                        chat(client, beta, "SKU: SAME-SKU"),
                    )
                    assert (
                        overloaded.status_code == 503
                        and overloaded.headers["Retry-After"] == "5"
                    )
                    assert (
                        sku_card.status == 200
                        and sku_card.seconds < main.settings.chat_turn_timeout_seconds
                        and "hub-beta" in sku_card.answer
                        and "https://beta.test/hub" in sku_card.answer
                    )
                    print(f"exact SKU with model busy: {sku_card.seconds * 1000:.1f}ms", flush=True)
                finally:
                    delayed = await delayed_task
                assert (
                    delayed.status_code == 200 and "deadline_exceeded" in delayed.text
                )
                assert "event: done" not in delayed.text and unaffected.status == 200
            assert (await chat(client, beta)).status == 200
            print(
                "provider delay cancelled; second shop and subsequent requests succeeded",
                flush=True,
            )

            _, control_engine = create_database(
                base.render_as_string(hide_password=False)
            )
            try:
                async with control_engine.connect() as control:
                    await control.execution_options(isolation_level="AUTOCOMMIT")
                    beta_name = make_url(urls[3]).database
                    assert beta_name is not None
                    await toggle_database(control, beta_name, enabled=False)
                    try:
                        started = perf_counter()
                        async with asyncio.timeout(
                            main.settings.shop_health_interval_seconds + 4
                        ):
                            while beta.id in registry.healthy:
                                assert (
                                    await chat(client, alpha, "Покажи категории")
                                ).status == 200
                                await asyncio.sleep(0.15)
                        failed, unaffected = await asyncio.gather(
                            chat(client, beta), chat(client, alpha)
                        )
                        assert failed.status == 503 and unaffected.status == 200
                        assert (await client.get("/health")).json()[
                            "database"
                        ] == "degraded"
                        print(
                            f"runtime outage isolated after {perf_counter() - started:.2f}s",
                            flush=True,
                        )
                    finally:
                        await toggle_database(control, beta_name, enabled=True)
                    started = perf_counter()
                    async with asyncio.timeout(
                        main.settings.shop_health_interval_seconds + 4
                    ):
                        while beta.id not in registry.healthy:
                            await asyncio.sleep(0.15)
                    assert (await chat(client, beta)).status == 200
                    assert (await client.get("/health")).json()["database"] == "ok"
                    print(
                        f"runtime recovery after {perf_counter() - started:.2f}s",
                        flush=True,
                    )
            finally:
                await control_engine.dispose()
