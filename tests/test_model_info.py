"""The context window we tell clients a model has: the largest of its members', when all known."""

import httpx
import pytest

from attorouter.config import parse_config
from attorouter.service import create_service_app

from .support import OPEN_KEY

CONFIG = (
    """
upstreams:
  - { name: small, type: openai, base_url: "http://s/v1", max_concurrent: 1, context: 8000, health: { probe: none } }
  - { name: large, type: openai, base_url: "http://l/v1", max_concurrent: 1, health: { probe: none } }
  - { name: unknown, type: openai, base_url: "http://u/v1", max_concurrent: 1, health: { probe: none } }
routers:
  r: { tiers: [ { upstreams: [small, large, unknown] } ] }
models:
  - { name: both, router: r, members: [ { upstream: small }, { upstream: large, context: 32000 } ] }
  - { name: one, router: r, members: [ { upstream: small } ] }
  - { name: partial, router: r, members: [ { upstream: small }, { upstream: unknown } ] }
  - { name: none, router: r, members: [ { upstream: unknown } ] }
"""
    + OPEN_KEY
)


@pytest.fixture
async def client():
    app = create_service_app(parse_config(CONFIG))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://s"
    ) as client:
        client.runtime = app.state.runtime  # type: ignore[attr-defined]
        yield client
    await app.state.runtime.aclose()


async def test_models_report_the_largest_window_under_every_name_clients_look_for(client):
    data = {m["id"]: m for m in (await client.get("/v1/models")).json()["data"]}
    for name, window in (("both", 32000), ("one", 8000)):
        m = data[name]
        assert m["context_length"] == m["max_context_length"] == m["max_model_len"] == window
        assert m["object"] == "model" and m["owned_by"] == "attorouter"


async def test_a_window_that_is_not_known_for_every_member_is_left_out(client):
    data = {m["id"]: m for m in (await client.get("/v1/models")).json()["data"]}
    for name in ("partial", "none"):  # a member with no window is never filtered: no limit to name
        assert not {"context_length", "max_context_length", "max_model_len"} & set(data[name])


async def test_a_single_model_and_the_anthropic_listing_carry_it_too(client):
    one = (await client.get("/v1/models/both")).json()
    assert one["context_length"] == 32000
    anthropic = {"anthropic-version": "2023-06-01"}
    r = await client.get("/v1/models", headers=anthropic)
    data = {m["id"]: m for m in r.json()["data"]}
    # Anthropic's field is max input: total − default_output (1024) when the server omits it
    assert data["both"]["max_input_tokens"] == 30976 and data["both"]["type"] == "model"
    assert "max_input_tokens" not in data["none"]
    assert (await client.get("/v1/models/one", headers=anthropic)).json()[
        "max_input_tokens"
    ] == 6976


async def test_ollama_show_reports_the_window_where_ollama_clients_read_it(client):
    shown = (await client.post("/api/show", json={"model": "both"})).json()
    assert shown["model_info"] == {
        "general.architecture": "attorouter",
        "attorouter.context_length": 32000,
    }
    assert shown["parameters"] == "num_ctx 32000"
    unknown = (await client.post("/api/show", json={"model": "none"})).json()
    assert unknown["model_info"] == {} and unknown["parameters"] == ""


async def test_a_discovered_window_counts_as_known(client):
    client.runtime.context_windows.set("unknown", 64000)  # a `context: auto` upstream reported it
    data = {m["id"]: m for m in (await client.get("/v1/models")).json()["data"]}
    assert data["none"]["context_length"] == 64000
    assert data["partial"]["context_length"] == 64000  # the largest of 8000 and 64000
