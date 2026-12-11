import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import ssl
import subprocess
from threading import Thread

import httpx
import pytest
from sqlalchemy.engine import make_url

from app import main
from app.schemas.shops import ShopConfig
from app.services.runtime.shops import Shops
from tests.integration.test_multishop import _config, _databases


@pytest.mark.skipif(
    os.getenv("RUN_STOREFRONT_TLS") != "1",
    reason="Requires OpenSSL, loopback HTTPS and a disposable PostgreSQL instance.",
)
async def test_checkout_with_two_storefronts_over_https(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    database_url = os.getenv("TEST_POSTGRES_URL")
    if not database_url or make_url(database_url).host not in {"127.0.0.1", "localhost", "::1"}:
        pytest.fail("Set TEST_POSTGRES_URL to a disposable local PostgreSQL database.")

    certificate, key = tmp_path / "cms.crt", tmp_path / "cms.key"
    subprocess.run(
        [
            "openssl", "req", "-x509", "-nodes", "-days", "1", "-newkey", "rsa:2048",
            "-subj", "/CN=localhost", "-addext", "subjectAltName=IP:127.0.0.1",
            "-keyout", str(key), "-out", str(certificate),
        ],
        check=True, capture_output=True, timeout=10,
    )
    monkeypatch.setenv("SSL_CERT_FILE", str(certificate))
    backend_keys = {"/alpha": "fixture-alpha-cms-key", "/beta": "fixture-beta-cms-key"}

    class StoreBackend(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.headers.get("Authorization") != f"Bearer {backend_keys[self.path]}":
                self.send_error(403)
                return
            data: dict[str, str] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if data["customer_id"] != "fixture-buyer":
                self.send_error(404)
                return
            if self.path == "/alpha" and data["cart_id"] == "during-outage":
                self.send_error(503)
                return
            total = "85.00" if self.path == "/alpha" else "90.00"
            body = json.dumps({
                "cart_id": data["cart_id"], "currency": "RUB", "subtotal": "100.00",
                "total_discount": "15.00" if self.path == "/alpha" else "10.00",
                "total": total, "applied_discounts": [],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), StoreBackend) as server:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(certificate, key)
        server.socket = tls.wrap_socket(server.socket, server_side=True)
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            async with _databases(make_url(database_url)) as urls:
                alpha, beta = (
                    ShopConfig.model_validate({
                        **_config(shop, url).model_dump(),
                        "storefront_quote_url": f"https://127.0.0.1:{server.server_port}/{shop}",
                        "storefront_quote_key": backend_keys[f"/{shop}"],
                    })
                    for shop, url in zip(("alpha", "beta"), urls)
                )
                monkeypatch.setattr(main, "shops", Shops([alpha, beta]))
                async with (
                    main.app.router.lifespan_context(main.app),
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=main.app), base_url="http://test"
                    ) as client,
                ):
                    async def quote(
                        shop: ShopConfig, cart: str, buyer: str = "fixture-buyer"
                    ) -> httpx.Response:
                        assert shop.storefront_api_key is not None
                        return await client.post(
                            "/api/storefront/chat/cart-quote",
                            headers={
                                "X-Storefront-Key": shop.storefront_api_key.get_secret_value(),
                                "X-Customer-ID": buyer,
                            },
                            json={"cart_id": cart},
                        )

                    first, second = await asyncio.gather(quote(alpha, "fixture"), quote(beta, "fixture"))
                    assert first.status_code == second.status_code == 200
                    assert first.json()["total"] == "85.00" and second.json()["total"] == "90.00"
                    assert (await quote(alpha, "fixture", "another-buyer")).status_code == 404
                    failed, other = await asyncio.gather(
                        quote(alpha, "during-outage"), quote(beta, "during-outage")
                    )
                    assert failed.status_code == 503
                    assert other.status_code == 200 and other.json()["total"] == "90.00"
        finally:
            server.shutdown()
            thread.join(timeout=5)
