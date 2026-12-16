"""Request tracing, usage statistics and body capture, through the real proxy path."""

import asyncio
import json

import httpx
import pytest
import websockets
from websockets.exceptions import InvalidStatus

from attorouter.admin import create_admin_app
from attorouter.config import parse_config
from attorouter.core.context import Assessment
from attorouter.runner import build_servers
from attorouter.service import create_service_app

from .support import fake_upstream, free_port

WATCHED = {"authorization": "Bearer watched-secret-123456"}
PLAIN = {"authorization": "Bearer plain-secret-1234567"}


def make_config(url: str, *, up_extra: str = "", extra: str = "") -> str:
    return f"""
upstreams:
  - {{ name: gpu, type: ollama, base_url: "{url}", max_concurrent: 1, health: {{ probe: none }}{up_extra} }}
routers:
  r:
    queue: {{ max_wait: 400ms }}
    tiers: [ {{ upstreams: [gpu] }} ]
models:
  - {{ name: m, router: r, members: [ {{ upstream: gpu, model: llama }} ] }}
  - {{ name: nousage, router: r, members: [ {{ upstream: gpu, model: no-usage }} ] }}
  - {{ name: rolefirst, router: r, members: [ {{ upstream: gpu, model: role-first }} ] }}
  - {{ name: paced, router: r, members: [ {{ upstream: gpu, model: paced-stream }} ] }}
  - {{ name: boom, router: r, members: [ {{ upstream: gpu, model: boom-500 }} ] }}
  - {{ name: emb, router: r, kind: embedding, members: [ {{ upstream: gpu, model: e }} ] }}
keys:
  - {{ name: watched, key: watched-secret-123456, capture_bodies: true }}
  - {{ name: plain, key: plain-secret-1234567 }}
{extra}"""


class Env:
    def __init__(self, upstream, app, client):
        self.upstream, self.app, self.client = upstream, app, client
        self.rt = app.state.runtime

    async def chat(self, model="m", headers=PLAIN, **extra):
        body = {"model": model, "messages": [{"role": "user", "content": "hi"}], **extra}
        return await self.client.post("/v1/chat/completions", json=body, headers=headers)

    def total(self, by, name, metric):
        series = self.rt.stats.series(by, metric)
        return series["totals"].get(name, 0)

    def events(self, sub, types=None):
        out = []
        while not sub.queue.empty():
            event = sub.queue.get_nowait()
            if types is None or event["type"] in types:
                out.append(event)
        return out


async def make_env(up_extra=""):
    ctx = fake_upstream()
    upstream = await ctx.__aenter__()
    app = create_service_app(parse_config(make_config(upstream.url, up_extra=up_extra)))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://svc")
    env = Env(upstream, app, client)

    async def close():
        await client.aclose()
        await env.rt.aclose()
        await ctx.__aexit__(None, None, None)

    return env, close


@pytest.fixture
async def env():
    e, close = await make_env()
    yield e
    await close()


# ------------------------------------------------------------------- usage stats


async def test_reported_usage_lands_in_every_rollup(env):
    r = await env.chat()
    assert r.status_code == 200
    for by, name in [("key", "plain"), ("group", "m"), ("router", "r"), ("upstream", "gpu")]:
        assert env.total(by, name, "requests") == 1
        assert env.total(by, name, "prompt_tokens") == 7
        assert env.total(by, name, "completion_tokens") == 2
        assert env.total(by, name, "estimated") == 0
    # the same numbers for Prometheus, by key and router too, and nothing flagged as estimated
    text = env.rt.metrics.render()
    who = 'key="plain",model="m",router="r"'
    assert f'attorouter_tokens_total{{{who},type="prompt",upstream="gpu"}} 7' in text
    assert f'attorouter_tokens_total{{{who},type="completion",upstream="gpu"}} 2' in text
    assert f'attorouter_estimated_requests_total{{{who},upstream="gpu"}} 0' in text


async def test_streaming_usage_is_requested_read_and_hidden_from_clients_that_didnt_ask(env):
    async with env.client.stream(
        "POST",
        "/v1/chat/completions",
        headers=PLAIN,
        json={"model": "m", "stream": True, "messages": []},
    ) as r:
        text = "".join([p async for p in r.aiter_text()])
    assert '"usage"' not in text
    assert env.upstream.last["body"]["stream_options"] == {"include_usage": True}
    assert env.total("key", "plain", "prompt_tokens") == 11
    assert env.total("key", "plain", "completion_tokens") == 3
    assert env.total("key", "plain", "cached_tokens") == 5


async def test_clients_that_asked_for_usage_still_get_it(env):
    body = {
        "model": "m",
        "stream": True,
        "messages": [],
        "stream_options": {"include_usage": True, "other": 1},
    }
    async with env.client.stream("POST", "/v1/chat/completions", headers=PLAIN, json=body) as r:
        text = "".join([p async for p in r.aiter_text()])
    assert '"usage"' in text
    assert env.upstream.last["body"]["stream_options"] == {"include_usage": True, "other": 1}


async def test_missing_usage_is_estimated_and_flagged():
    env, close = await make_env(up_extra=", stream_usage: false")
    try:
        async with env.client.stream(
            "POST",
            "/v1/chat/completions",
            headers=PLAIN,
            json={
                "model": "m",
                "stream": True,
                "messages": [{"role": "user", "content": "x" * 30}],
            },
        ) as r:
            await r.aread()
        assert "stream_options" not in env.upstream.last["body"]  # the escape hatch works
        assert env.total("key", "plain", "estimated") == 1
        assert env.total("key", "plain", "prompt_tokens") > 10  # ~ (30 chars + overhead) / 3
        assert env.total("key", "plain", "completion_tokens") == 4  # one per streamed event

        await env.chat("nousage")
        assert env.total("group", "nousage", "estimated") == 1
        text = env.rt.metrics.render()
        assert (
            'attorouter_estimated_requests_total{key="plain",model="nousage",router="r",'
            'upstream="gpu"} 1' in text
        )
        assert (
            env.total("group", "nousage", "completion_tokens") == 4
        )  # "hello there" / 3, rounded up
    finally:
        await close()


async def test_failures_and_rejections_are_counted(env):
    assert (await env.chat("boom")).status_code == 500
    assert env.total("group", "boom", "failed") == 1 and env.total("upstream", "gpu", "failed") == 1

    lease = env.rt.scheduler.submit(
        env.rt.groups["m"], owner="x", owner_limit=None, priority=1, assessment=Assessment()
    ).future.result()
    assert (await env.chat("m")).status_code == 503  # queue timeout
    assert env.total("group", "m", "failed") == 1
    lease.release()


# ------------------------------------------------------------------ live events


async def test_a_request_walks_through_its_lifecycle(env):
    sub = env.rt.monitor.subscribe()
    await env.chat(stream=True)
    updates = [e for e in env.events(sub, {"request.update"})]
    assert [e["state"] for e in updates][0] == "received"
    assert updates[-1]["state"] == "completed"
    assert {"routed", "streaming"} <= {e["state"] for e in updates}
    done = updates[-1]
    assert done["key"] == "plain" and done["model"] == "m" and done["upstream"] == "gpu"
    assert (
        done["upstream_model"] == "llama"
        and done["prompt_tokens"] == 11
        and done["completion_tokens"] == 3
    )
    assert done["ttft_ms"] is not None and done["duration_ms"] is not None
    assert done["has_body"] is False
    assert env.rt.monitor.recent[-1].id == done["id"] and not env.rt.monitor.active


async def test_ttft_waits_for_generated_content_and_skips_replies_that_arent_streamed(env):
    sub = env.rt.monitor.subscribe()
    await env.chat("rolefirst", stream=True)  # a role-only event arrives at once, the text 0.3s on
    updates = [e for e in env.events(sub, {"request.update"})]
    waiting = next(e for e in updates if e.get("sent_since") is not None)
    assert waiting["ttft_ms"] is None  # live TTFT ticks from sent_since until the first content
    streamed = updates[-1]
    assert streamed["ttft_ms"] >= 250 and streamed["sent_since"] is None
    assert "attorouter_time_to_first_token_seconds_count" in env.rt.metrics.render()

    await env.chat()  # not streamed: there is no first token to time
    whole = [e for e in env.events(sub, {"request.update"})][-1]
    assert (
        whole["state"] == "completed" and whole["ttft_ms"] is None and whole["sent_since"] is None
    )


async def test_streaming_rows_publish_a_live_token_rate(env):
    sub = env.rt.monitor.subscribe()
    task = asyncio.create_task(env.chat("paced", stream=True))
    live = None
    for _ in range(40):
        await asyncio.sleep(0.05)
        for event in env.events(sub, {"request.update"}):
            if event.get("generating_since") is not None and event.get("completion_tokens"):
                live = event
        if live is not None:
            break
    assert live is not None and live["state"] == "streaming" and live["estimated"]
    assert live["tokens_per_s"] is not None and live["tokens_per_s"] > 0
    await task
    final = [e for e in env.events(sub, {"request.update"}) if e["state"] == "completed"][-1]
    assert final["generating_since"] is None and final["estimated"] is False
    assert final["completion_tokens"] == 3 and final["tokens_per_s"] is not None


async def test_queued_requests_report_their_position_and_slot_use(env):
    sub = env.rt.monitor.subscribe()
    lease = env.rt.scheduler.submit(
        env.rt.groups["m"], owner="x", owner_limit=None, priority=1, assessment=Assessment()
    ).future.result()
    task = asyncio.create_task(env.chat())
    await asyncio.sleep(0.1)
    queued = [
        e for e in env.events(sub) if e["type"] == "request.update" and e["state"] == "queued"
    ]
    assert queued and queued[-1]["queue_pos"] == 1
    assert queued[-1]["status"] == 'waiting for router "r" (position 1)'
    snapshot = env.rt.monitor.snapshot()
    assert (
        snapshot["upstreams"][0]["in_flight"] == 1 and snapshot["upstreams"][0]["queued_for"] == 1
    )
    lease.release()
    assert (await task).status_code == 200
    events = env.events(sub)
    assert any(e["type"] == "upstream.update" and e["in_flight"] == 0 for e in events)
    assert events[-1]["type"] in {"request.update", "upstream.update"}


async def test_unavailable_upstream_has_its_own_waiting_text():
    env, close = await make_env(up_extra=", paused: true")
    try:
        sub = env.rt.monitor.subscribe()
        r = await env.chat()
        assert r.status_code == 503
        texts = [e["status"] for e in env.events(sub, {"request.update"})]
        assert "waiting for an available upstream" in texts
        assert texts[-1].startswith("failed:")
    finally:
        await close()


# ------------------------------------------------------------------ body capture


def collect_text(events, request_id):
    return "".join(
        e["text"] or "" for e in events if e["type"] == "request.delta" and e["id"] == request_id
    )


async def test_bodies_flow_only_for_capture_keys_and_only_to_connected_watchers(env):
    sub = env.rt.monitor.subscribe()
    image = "data:image/png;base64," + "A" * 4096
    body = {
        "model": "m",
        "stream": True,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": image}},
                ],
            }
        ],
    }
    async with env.client.stream("POST", "/v1/chat/completions", headers=WATCHED, json=body) as r:
        request_id = r.headers["x-attorouter-request-id"]
        await r.aread()
    events = env.events(sub)
    request = next(e for e in events if e["type"] == "request.body")
    assert request["id"] == request_id
    assert request["request"]["messages"][0]["content"][0]["text"] == "describe"
    assert "AAAA" not in json.dumps(request) and "[image: image/png" in json.dumps(request)
    assert collect_text(events, request_id) == "tok tok tok "
    end = next(e for e in events if e["type"] == "request.end")
    assert end["finish_reason"] == "stop" and end["error"] is None
    assert next(e for e in events if e["type"] == "request.update" and e["id"] == request_id)[
        "has_body"
    ] in (True, False)
    assert env.rt.monitor.recent[-1].has_body is True

    # a key without capture_bodies produces no text events, even for a connected watcher
    await env.chat(headers=PLAIN, stream=True)
    assert [
        e for e in env.events(sub) if e["type"] in {"request.body", "request.delta", "request.end"}
    ] == []


async def test_nothing_is_captured_when_nobody_is_watching(env):
    await env.chat(headers=WATCHED, stream=True)
    assert env.rt.monitor.recent[-1].has_body is False
    # watching from now on captures the next request, with no further opt-in
    sub = env.rt.monitor.subscribe()
    await env.chat(headers=WATCHED, stream=True)
    assert any(e["type"] == "request.body" for e in env.events(sub))
    assert env.rt.monitor.recent[-1].has_body is True


async def test_non_streaming_replies_and_embeddings_are_captured_sensibly(env):
    sub = env.rt.monitor.subscribe()
    r = await env.chat(headers=WATCHED)
    events = env.events(sub)
    assert collect_text(events, r.headers["x-attorouter-request-id"]) == "hello there"

    r = await env.client.post(
        "/v1/embeddings", headers=WATCHED, json={"model": "emb", "input": "vectorize me"}
    )
    rid = r.headers["x-attorouter-request-id"]
    events = env.events(sub)
    kinds = [
        e["type"]
        for e in events
        if e.get("id") == rid and e["type"] in {"request.body", "request.delta", "request.end"}
    ]
    assert kinds == ["request.body", "request.delta", "request.end"]
    summary = json.loads(collect_text(events, rid))
    assert summary["data"] == [{"object": "embedding", "index": 0, "embedding": "[vector: 2 dims]"}]
    assert "usage" in summary


# --------------------------------------------------- admin: WebSocket and pages


async def test_stats_endpoints_and_pages_on_the_admin_app(env):
    await env.chat()
    app = create_admin_app(env.app.state.loaded, env.rt)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://localhost:4001",
        headers={"host": "localhost:4001"},
    ) as c:
        series = (
            await c.get("/admin/stats", params={"by": "key", "metric": "total_tokens"})
        ).json()
        assert series["totals"] == {"plain": 9} and series["persistent"] is False
        assert (await c.get("/admin/stats", params={"by": "bogus"})).status_code == 400
        raw = (await c.get("/admin/stats/raw")).json()
        assert (
            raw["version"] == 2 and raw["tiers"][0]["buckets"][0]["key"]["plain"]["requests"] == 1
        )
        monitor_page, usage_page = await c.get("/"), await c.get("/usage")
        assert monitor_page.status_code == 200 and "Monitor" in monitor_page.text
        assert usage_page.status_code == 200 and "Usage" in usage_page.text
        assert (await c.get("/static/monitor.js")).status_code == 200
        assert (await c.get("/static/usage.js")).status_code == 200
        assert (await c.get("/static/logo.svg")).status_code == 200


async def test_stats_are_flushed_to_the_state_dir_on_shutdown(tmp_path):
    async with fake_upstream() as up:
        text = make_config(up.url) + f"\nserver: {{ state_dir: {tmp_path / 'state'} }}\n"
        app = create_service_app(parse_config(text))
        rt = app.state.runtime
        rt.start()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://s"
        ) as c:
            await c.post("/v1/chat/completions", headers=PLAIN, json={"model": "m", "messages": []})
        await rt.aclose()
        data = json.loads((tmp_path / "state" / "stats.json").read_text())
        assert data["tiers"][0]["buckets"][0]["key"]["plain"]["prompt_tokens"] == 7


async def test_the_websocket_streams_snapshot_updates_and_bodies_for_capture_keys():
    async with fake_upstream() as up:
        service_port, admin_port = free_port(), free_port()
        text = (
            make_config(up.url)
            + f"\nserver: {{ host: 127.0.0.1, port: {service_port} }}\nadmin: {{ port: {admin_port} }}\n"
        )
        loaded = parse_config(text)
        servers = build_servers(loaded)
        tasks = [asyncio.create_task(s.serve()) for s in servers]
        try:
            for _ in range(100):
                if all(s.started for s in servers):
                    break
                await asyncio.sleep(0.05)
            ws_url = f"ws://127.0.0.1:{admin_port}/admin/ws"

            async def read_until(ws, predicate, limit=50):
                for _ in range(limit):
                    event = json.loads(await asyncio.wait_for(ws.recv(), 3))
                    if predicate(event):
                        return event
                raise AssertionError("event never arrived")

            async def call(headers):
                async with httpx.AsyncClient(timeout=5) as c:
                    return await c.post(
                        f"http://127.0.0.1:{service_port}/v1/chat/completions",
                        headers=headers,
                        json={
                            "model": "m",
                            "stream": True,
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                    )

            async with websockets.connect(ws_url) as ws:
                snapshot = json.loads(await ws.recv())
                assert snapshot["type"] == "snapshot" and snapshot["upstreams"][0]["name"] == "gpu"

                await call(WATCHED)
                body = await read_until(ws, lambda e: e["type"] == "request.body")
                assert body["request"]["messages"][0]["content"] == "hi"
                done = await read_until(
                    ws, lambda e: e["type"] == "request.update" and e["state"] == "completed"
                )
                assert done["key"] == "watched" and done["completion_tokens"] == 3

                await call(PLAIN)  # a key without capture_bodies sends no text
                seen = []
                while True:
                    event = json.loads(await asyncio.wait_for(ws.recv(), 3))
                    seen.append(event["type"])
                    if event["type"] == "request.update" and event["state"] == "completed":
                        break
                assert "request.body" not in seen and "request.delta" not in seen

            # a cross-origin page cannot open the monitor socket
            with pytest.raises(InvalidStatus):
                async with websockets.connect(ws_url, origin="http://evil.example"):
                    pass
        finally:
            for s in servers:
                s.should_exit = True
            await asyncio.gather(*tasks)
