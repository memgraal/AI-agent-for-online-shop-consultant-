"""Opt-in restore drill for separate shop backups."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
from time import perf_counter

import httpx
import pytest
from sqlalchemy.engine import URL, make_url

from app import main
from app.backup import backup
from app.schemas.shops import ShopConfig
from app.services.runtime.shops import Shops
from tests.integration.test_multishop import _config, _databases


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_BACKUP_DRILL") != "1",
    reason="Requires disposable PostgreSQL and local pg_dump/pg_restore.",
)
_POLICY = "/api/admin/assistant/knowledge/supplier-policy"
_CHAT = "/api/chat"


@asynccontextmanager
async def shop_api(
    monkeypatch: pytest.MonkeyPatch, shops: list[ShopConfig]
) -> AsyncIterator[httpx.AsyncClient]:
    with monkeypatch.context() as settings:
        settings.setattr(main.settings, "shops", shops)
        settings.setattr(main, "shops", Shops(shops))
        async with (
            main.app.router.lifespan_context(main.app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main.app),
                base_url="http://backup-test",
            ) as client,
        ):
            assert main.shops.healthy == {shop.id for shop in shops}
            yield client


async def restore(archive: Path, url: URL) -> None:
    assert url.database is not None and re.fullmatch(
        r"multishop_[0-9a-f]{32}", url.database
    )
    env = {
        name: value for name, value in os.environ.items() if not name.startswith("PG")
    }
    env.update(
        PGHOST=url.host or "", PGPORT=str(url.port or 5432), PGUSER=url.username or ""
    )
    command = await asyncio.create_subprocess_exec(
        "pg_restore",
        "--exit-on-error",
        "--no-owner",
        "--no-acl",
        "--no-password",
        "--dbname",
        url.database,
        str(archive),
        env=env,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await command.communicate()
    assert command.returncode == 0, stderr.decode(errors="replace")


async def test_restores_two_shops_and_serves_their_approved_policies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = make_url(os.environ["TEST_POSTGRES_URL"])
    assert target.host == "127.0.0.1" and target.database == "agent_supplier"
    async with _databases(target) as urls:
        original = [_config("alpha", urls[0]), _config("beta", urls[3])]
        policies = {"alpha": ("1200", "1\u00a0200"), "beta": ("2400", "2\u00a0400")}
        async with shop_api(monkeypatch, original) as client:
            for shop in original:
                fee, _ = policies[shop.id]
                reply = await client.put(
                    _POLICY,
                    headers={"X-Admin-Key": shop.admin_api_key.get_secret_value()},
                    json={
                        "cities": [
                            {
                                "city": "Москва",
                                "source_url": f"https://{shop.id}.test/policy",
                                "delivery": {"fee_rub": fee},
                            }
                        ]
                    },
                )
                assert reply.status_code == 200 and reply.json()["version"] == 1
            write_start = perf_counter()
            export = await asyncio.to_thread(backup, tmp_path / "archives")
            backup_seconds = perf_counter() - write_start

        manifest = json.loads((export / "manifest.json").read_text())
        assert set(manifest["sha256"]) == {"alpha.dump", "beta.dump"}
        for name, expected in manifest["sha256"].items():
            with (export / name).open("rb") as stream:
                assert file_digest(stream, "sha256").hexdigest() == expected

        recovery_start = perf_counter()
        await asyncio.gather(
            restore(export / "alpha.dump", make_url(urls[1])),
            restore(export / "beta.dump", make_url(urls[4])),
        )
        recovered = [_config("alpha", urls[1]), _config("beta", urls[4])]
        async with shop_api(monkeypatch, recovered) as client:
            for shop in recovered:
                response = await client.post(
                    _CHAT,
                    headers={"Origin": shop.origins[0]},
                    json={"message": "Сколько стоит доставка по городу Москва?"},
                )
                assert response.status_code == 200, response.text
                assert policies[shop.id][1] in response.json()["answer"]
                assert f"https://{shop.id}.test/policy" in response.json()["answer"]
            print(
                f"backup drill: 2 archives, backup={backup_seconds:.2f}s, restore and API={perf_counter() - recovery_start:.2f}s"
            )
