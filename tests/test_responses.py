"""/v1/responses: a stored response can only be continued on the upstream that created it."""

import json

import httpx
import pytest

from attorouter.config import parse_config
from attorouter.core.responses import ResponsePins
from attorouter.service import create_service_app

from .support import fake_upstream
from .test_anthropic import total

A = {"authorization": "Bearer key-a-123456789"}
B = {"authorization": "Bearer key-b-123456789"}


def config(url1: str, url2: str, *, extra: str = "", state_dir: str | None = None) -> str:
    server = f"server: {{ state_dir: {state_dir} }}" if state_dir else ""
    return f"""
{server}
{extra}
upstreams:
  - {{ name: u1, type: openai, base_url: "{url1}/v1", max_concurrent: 4, health: {{ probe: none }} }}
  - {{ name: u2, type: openai, base_url: "{url2}/v1", max_concurrent: 4, health: {{ probe: none }} }}
  - {{ name: claude, type: anthropic, base_url: "{url1}", api_key: x, max_concurrent: 2, health: {{ probe: none }} }}
routers:
  r:
    queue: {{ max_wait: 300ms }}
    tiers: [ {{ upstreams: [u1, u2], select: round_robin }} ]
  anth: {{ tiers: [ {{ upstreams: [claude] }} ] }}
keys:
  - {{ name: a, key: key-a-123456789 }}
  - {{ name: b, key: key-b-123456789 }}
models:
  - {{ name: gpt, router: r, members: [ {{ upstream: u1, model: m1 }}, {{ upstream: u2, model: m2 }} ] }}
  - {{ name: claude-m, router: anth, members: [ {{ upstream: claude, model: c }} ] }}
"""


@pytest.fixture
async def env(request):
    extra = getattr(request, "param", "")
    async with fake_upstream() as one, fake_upstream() as two:
        app = create_service_app(parse_config(config(one.url, two.url, extra=extra)))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://s"
        ) as client:
            env = type("Env", (), {})()
            env.one, env.two, env.client, env.app = one, two, client, app
            env.runtime = app.state.runtime
            env.by_id = lambda rid: one if f"_{one.port}_" in rid else two
            yield env
        await app.state.runtime.aclose()


async def create(env, headers=A, **extra):
    r = await env.client.post(
        "/v1/responses", json={"model": "gpt", "input": "hi", **extra}, headers=headers
    )
    assert r.status_code == 200, r.text
    return r.json()["id"]


# ------------------------------------------------------------------ units


def test_pins_expire_evict_and_survive_a_restart(tmp_path):
    now = [1000.0]
    path = tmp_path / "pins.json"
    pins = ResponsePins(ttl=100, max_entries=2, path=path, clock=lambda: now[0])
    pins.put("r1", "u1", "g", "a")
    now[0] += 10
    pins.put("r2", "u2", "g", "a")
    pins.put("r3", "u2", "g", "a")  # over the limit: the oldest goes
    assert pins.get("r1") is None and pins.get("r3").upstream == "u2"
    assert pins.flush() is True
    again = ResponsePins(ttl=100, max_entries=2, path=path, clock=lambda: now[0])
    assert again.get("r2").owner == "a" and len(again) == 2
    now[0] += 200
    assert again.get("r2") is None  # past its ttl


def test_an_unreadable_pins_file_is_ignored(tmp_path):
    path = tmp_path / "pins.json"
    path.write_text("{not json")
    assert len(ResponsePins(ttl=1, max_entries=1, path=path)) == 0


# ------------------------------------------------------------------ routing


async def test_a_follow_up_goes_to_the_upstream_that_created_the_response(env):
    first = await create(env)
    owner = env.by_id(first)
    before = len(owner.requests)
    for _ in range(6):  # round_robin would alternate; the pin does not
        again = await create(env, previous_response_id=first)
        assert env.by_id(again) is owner
    assert len(owner.requests) == before + 6
    other = env.two if owner is env.one else env.one
    assert all(r["path"] != "/v1/responses" or "previous" not in r["body"] for r in other.requests)


async def test_the_member_model_is_substituted(env):
    rid = await create(env)
    owner = env.by_id(rid)
    expected = "m1" if owner is env.one else "m2"
    assert owner.last["body"]["model"] == expected
    assert "stream_options" not in owner.last["body"]


async def test_another_key_cannot_continue_or_read_the_response(env):
    rid = await create(env, headers=A)
    r = await env.client.post(
        "/v1/responses",
        json={"model": "gpt", "input": "x", "previous_response_id": rid},
        headers=B,
    )
    assert r.status_code == 404 and r.json()["error"]["code"] == "previous_response_not_found"
    assert (await env.client.get(f"/v1/responses/{rid}", headers=B)).status_code == 404
    assert (await env.client.delete(f"/v1/responses/{rid}", headers=B)).status_code == 404
    assert (await env.client.get(f"/v1/responses/{rid}", headers=A)).status_code == 200


async def test_an_unknown_id_is_rejected_by_default(env):
    r = await env.client.post(
        "/v1/responses",
        json={"model": "gpt", "input": "x", "previous_response_id": "resp_nope"},
        headers=A,
    )
    assert r.status_code == 404 and "resp_nope" in r.json()["error"]["message"]
    assert env.one.requests == [] and env.two.requests == []


@pytest.mark.parametrize("env", ["response_pins: { unknown_id: route }"], indirect=True)
async def test_unknown_ids_can_be_routed_normally_instead(env):
    r = await env.client.post(
        "/v1/responses",
        json={"model": "gpt", "input": "x", "previous_response_id": "resp_old"},
        headers=A,
    )
    assert r.status_code == 200


async def test_store_false_responses_are_not_pinned(env):
    rid = await create(env, store=False)
    assert len(env.runtime.response_pins) == 0 and rid


async def test_a_pinned_upstream_that_is_down_fails_instead_of_moving(env):
    rid = await create(env)
    owner = env.by_id(rid)
    name = "u1" if owner is env.one else "u2"
    env.runtime.health.record_probe(name, False, "down")
    for _ in range(3):
        env.runtime.health.record_probe(name, False, "down")
    r = await env.client.post(
        "/v1/responses",
        json={"model": "gpt", "input": "x", "previous_response_id": rid},
        headers=A,
    )
    assert r.status_code == 503
    other = env.two if owner is env.one else env.one
    assert all(x["body"] is None or "previous_response_id" not in x["body"] for x in other.requests)


async def test_a_response_cannot_be_continued_under_a_group_that_lacks_its_upstream(env):
    rid = await create(env)
    env.runtime.response_pins.put(rid, "claude", "gpt", "a")  # pretend it lives elsewhere
    r = await env.client.post(
        "/v1/responses",
        json={"model": "gpt", "input": "x", "previous_response_id": rid},
        headers=A,
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "previous_response_wrong_model"


async def test_conversation_is_refused_rather_than_misrouted(env):
    r = await env.client.post(
        "/v1/responses",
        json={"model": "gpt", "input": "x", "conversation": "conv_1"},
        headers=A,
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_feature"


async def test_anthropic_upstreams_have_no_responses_api(env):
    r = await env.client.post("/v1/responses", json={"model": "claude-m", "input": "x"}, headers=A)
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_endpoint"


# ------------------------------------------------------------------ the other verbs


async def test_get_delete_cancel_and_input_items_reach_the_right_upstream(env):
    rid = await create(env)
    owner = env.by_id(rid)
    r = await env.client.get(f"/v1/responses/{rid}?include[]=x", headers=A)
    assert r.status_code == 200 and r.json()["id"] == rid
    assert owner.last["path"] == f"/v1/responses/{rid}" and owner.last["query"] == "include[]=x"
    assert (await env.client.get(f"/v1/responses/{rid}/input_items", headers=A)).status_code == 200
    assert (await env.client.post(f"/v1/responses/{rid}/cancel", headers=A)).json()["status"] == (
        "cancelled"
    )
    assert owner.last["path"].endswith("/cancel")
    deleted = await env.client.delete(f"/v1/responses/{rid}", headers=A)
    assert deleted.json() == {"id": rid, "deleted": True}
    assert (await env.client.get(f"/v1/responses/{rid}", headers=A)).status_code == 404


# ------------------------------------------------------------------ streaming and usage


async def test_streams_are_pinned_from_response_created_and_usage_is_counted(env):
    async with env.client.stream(
        "POST", "/v1/responses", json={"model": "gpt", "input": "hi", "stream": True}, headers=A
    ) as r:
        text = "".join([part async for part in r.aiter_text()])
    assert "response.completed" in text
    rid = json.loads(
        next(
            line[6:]
            for line in text.splitlines()
            if line.startswith("data: ") and "response.created" in line
        )
    )["response"]["id"]
    assert env.runtime.response_pins.get(rid).upstream in ("u1", "u2")
    raw = env.runtime.stats.raw()
    assert total(raw, "prompt_tokens") >= 21 and total(raw, "completion_tokens") >= 4
    assert total(raw, "cached_tokens") >= 8


async def test_non_streaming_usage_and_pinning(env):
    rid = await create(env)
    assert env.runtime.response_pins.get(rid).owner == "a"
    assert total(env.runtime.stats.raw(), "cached_tokens") >= 8


# ------------------------------------------------------------------ persistence


async def test_pins_are_saved_and_reloaded_through_state_dir(tmp_path):
    async with fake_upstream() as one, fake_upstream() as two:
        text = config(one.url, two.url, state_dir=str(tmp_path))
        app = create_service_app(parse_config(text))
        runtime = app.state.runtime
        runtime.start()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://s"
        ) as client:
            r = await client.post("/v1/responses", json={"model": "gpt", "input": "hi"}, headers=A)
            rid = r.json()["id"]
        await runtime.aclose()  # flushes
        assert rid in (tmp_path / "response_pins.json").read_text()

        again = create_service_app(parse_config(text)).state.runtime
        assert again.response_pins.get(rid).owner == "a"
