"""The model names an upstream reports, for the model group form's dropdown."""

import httpx

from attorouter.admin import create_admin_app
from attorouter.config.schema import Upstream
from attorouter.core import Runtime
from attorouter.core.modellist import models_request, parse_models

from .test_manage import BASE, admin_client, runtime_for


def upstream(kind: str, **extra) -> Upstream:
    return Upstream.model_validate(
        {"name": "u", "type": kind, "base_url": "http://u.test/v1", "max_concurrent": 1, **extra}
    )


def test_the_three_reply_shapes_are_read():
    assert parse_models({"data": [{"id": "b"}, {"id": "a"}, {"id": "a"}]}) == ["a", "b"]
    assert parse_models({"models": [{"name": "llama3:latest"}, {"model": "x"}]}) == [
        "llama3:latest",
        "x",
    ]
    assert parse_models({"data": ["plain"]}) == ["plain"]
    # one entry per quantisation: each is asked for as `id:quant`, the bare id stays as well
    quants = {
        "data": [
            {"id": "org/m-GGUF", "quant": "UD-Q8_K_XL", "loaded": True},
            {"id": "org/m-GGUF", "quant": "Q4_K_M"},
            {"id": "org/other:Q2_K", "quant": "Q2_K"},
        ]
    }
    assert parse_models(quants) == [
        "org/m-GGUF",
        "org/m-GGUF:Q4_K_M",
        "org/m-GGUF:UD-Q8_K_XL",
        "org/other:Q2_K",
    ]
    assert parse_models([]) == [] and parse_models({"data": None}) == []


def test_each_upstream_type_is_asked_where_it_answers():
    url, headers = models_request(upstream("openai", api_key="k"))
    assert url == "http://u.test/v1/models" and headers["authorization"] == "Bearer k"
    url, _ = models_request(upstream("ollama", base_url="http://u.test"))
    assert url == "http://u.test/api/tags"
    url, headers = models_request(upstream("anthropic", api_key="k", base_url="http://u.test"))
    assert url.startswith("http://u.test/v1/models") and headers["x-api-key"] == "k"


async def test_the_admin_endpoint_lists_what_the_upstream_serves():
    rt: Runtime = runtime_for(
        BASE.replace("max_concurrent: 1,", "max_concurrent: 1, models: [m, m1],", 1)
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "a.test":
            return httpx.Response(200, json={"data": [{"id": "m1"}, {"id": "m"}, {"id": "other"}]})
        return httpx.Response(503)

    for name in rt.clients:
        rt.clients[name] = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with admin_client(create_admin_app(rt.loaded, rt)) as c:
        got = await c.get("/admin/upstreams/a/models")
        # `other` is not in the upstream's allow-list, so it could never be routed there
        assert got.status_code == 200 and got.json()["models"] == ["m", "m1"]

        down = await c.get("/admin/upstreams/b/models")
        assert down.status_code == 502 and "503" in down.json()["error"]

        assert (await c.get("/admin/upstreams/ghost/models")).status_code == 404
    await rt.aclose()
