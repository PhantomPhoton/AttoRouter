import httpx
import pytest

from attorouter.admin import AdminGuard, create_admin_app
from attorouter.config import load_config, parse_config
from attorouter.service import create_service_app

from .support import write_config


def client_for(app, host: str = "localhost:4001") -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=f"http://{host}", headers={"host": host}
    )


@pytest.fixture
def admin_app(minimal_yaml, tmp_path):
    return create_admin_app(load_config(write_config(tmp_path / "config", minimal_yaml)))


UPSTREAMS = """upstreams:
  - { name: a, type: openai, base_url: "http://a.lan/v1", max_concurrent: 1 }
  - { name: b, type: ollama, base_url: "http://b.lan:11434", max_concurrent: 2 }
"""


async def test_healthz_and_state(admin_app):
    async with client_for(admin_app) as c:
        assert (await c.get("/healthz")).json() == {"status": "ok"}
        state = (await c.get("/admin/state")).json()
        assert [u["name"] for u in state["upstreams"]] == ["a", "b"]
        assert state["models"] == ["m"]


async def test_any_host_is_accepted_by_default(admin_app):
    async with client_for(admin_app, "whatever.example:4001") as c:
        assert (await c.get("/healthz")).status_code == 200


async def test_listing_hosts_turns_the_host_filter_on(minimal_yaml):
    app = create_admin_app(
        parse_config(minimal_yaml + "\nadmin: { allowed_hosts: [attorouter.lan] }\n")
    )
    async with client_for(app, "evil.example:4001") as c:
        assert (await c.get("/healthz")).status_code == 400


async def test_allowed_hosts_extend_loopback(minimal_yaml):
    app = create_admin_app(
        parse_config(minimal_yaml + "\nadmin: { allowed_hosts: [attorouter.lan] }\n")
    )
    async with client_for(app, "attorouter.lan") as c:
        assert (await c.get("/healthz")).status_code == 200
    async with client_for(app, "127.0.0.1:4001") as c:
        assert (await c.get("/healthz")).status_code == 200


async def test_cross_origin_post_is_rejected_but_get_is_not(admin_app):
    async with client_for(admin_app) as c:
        evil = {"origin": "http://evil.example"}
        r = await c.post("/admin/config/upstreams/validate", content="x", headers=evil)
        assert r.status_code == 403
        assert (await c.get("/admin/state", headers=evil)).status_code == 200


async def test_same_origin_and_no_origin_post_allowed(admin_app):
    async with client_for(admin_app) as c:
        same = {"origin": "http://localhost:4001"}
        r = await c.post("/admin/config/upstreams/validate", content=UPSTREAMS, headers=same)
        assert r.status_code == 200 and r.json()["ok"] is True
        r = await c.post("/admin/config/upstreams/validate", content=UPSTREAMS)  # no Origin
        assert r.status_code == 200


async def test_validate_endpoint_reports_problems_without_echoing_values(admin_app):
    bad = UPSTREAMS.replace("max_concurrent: 1", "max_concurrent: super-secret")
    async with client_for(admin_app) as c:
        invalid_field = (await c.post("/admin/config/upstreams/validate", content=bad)).json()
        models = "models:\n  - { name: m, router: nope, members: [a, b] }\n"
        cross_ref = (await c.post("/admin/config/models/validate", content=models)).json()
        wrong_key = (await c.post("/admin/config/models/validate", content=UPSTREAMS)).json()
        assert (await c.post("/admin/config/nope/validate", content="x")).status_code == 404
    assert invalid_field["ok"] is False
    assert any("max_concurrent" in p for p in invalid_field["problems"])
    assert all(p.startswith("upstreams.yaml: ") for p in invalid_field["problems"])
    assert "super-secret" not in str(invalid_field)
    assert any("unknown router" in p for p in cross_ref["problems"])
    assert any(
        "models.yaml: unexpected top-level key 'upstreams'" in p for p in wrong_key["problems"]
    )


async def test_service_app_has_no_admin_surface(minimal_yaml):
    app = create_service_app(parse_config(minimal_yaml))
    async with client_for(app, "service.lan") as c:
        assert (await c.get("/healthz")).json() == {"status": "ok"}
        assert (await c.get("/admin/state")).status_code == 404
        assert (await c.post("/admin/config/upstreams/validate", content="x")).status_code in (
            404,
            405,
        )
        assert (await c.get("/docs")).status_code == 404


async def test_websocket_origin_and_host_checks():
    reached = []

    async def inner(scope, receive, send):
        reached.append(scope["type"])

    guard = AdminGuard(inner, allowed_hosts=["admin.lan"])
    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "websocket.connect"}

    def scope(host, origin=None):
        headers = [(b"host", host.encode())]
        if origin:
            headers.append((b"origin", origin.encode()))
        return {"type": "websocket", "headers": headers}

    await guard(scope("admin.lan", "http://admin.lan"), receive, send)
    assert reached == ["websocket"]

    await guard(scope("admin.lan", "http://evil.example"), receive, send)
    await guard(scope("evil.example"), receive, send)
    assert reached == ["websocket"]
    assert [m["type"] for m in sent] == ["websocket.close", "websocket.close"]


async def test_ipv6_loopback_host_allowed(admin_app):
    async with client_for(admin_app, "[::1]:4001") as c:
        assert (await c.get("/healthz")).status_code == 200
