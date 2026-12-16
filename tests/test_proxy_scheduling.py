"""The scheduler wired into the HTTP path: context fit, queueing, priority, retries."""

import asyncio

import httpx
import pytest

from attorouter.config import parse_config
from attorouter.core.context import Assessment
from attorouter.service import create_service_app

from .support import fake_upstream, free_port, serve_app


def make_config(url: str, *, dead_url: str = "http://127.0.0.1:9") -> str:
    return f"""
upstreams:
  - {{ name: small, type: ollama, base_url: "{url}", max_concurrent: 1, context: 4000, health: {{ probe: none }} }}
  - {{ name: big, type: openai, base_url: "{url}/v1", max_concurrent: 1, context: 100000, health: {{ probe: none }} }}
  - {{ name: bad, type: ollama, base_url: "{url}", max_concurrent: 1, health: {{ probe: none }} }}
  - {{ name: dead, type: openai, base_url: "{dead_url}/v1", max_concurrent: 1, health: {{ probe: none }} }}
routers:
  r:
    queue: {{ max_wait: 400ms, max_depth: 5 }}
    tiers:
      - upstreams: [small]
      - upstreams: [big]
  nocheck:
    context_check: {{ enabled: false }}
    tiers: [ {{ upstreams: [small] }} ]
  flaky:
    queue: {{ max_wait: 400ms }}
    tiers:
      - upstreams: [bad]
      - upstreams: [big]
  deadfirst:
    queue: {{ max_wait: 400ms }}
    tiers:
      - upstreams: [dead]
      - upstreams: [big]
models:
  - {{ name: chat, router: r, members: [{{ upstream: small, model: llama-small }}, {{ upstream: big, model: gpt-big }}] }}
  - {{ name: tiny, router: r, members: [{{ upstream: small, model: llama-small }}] }}
  - {{ name: unchecked, router: nocheck, members: [{{ upstream: small, model: llama-small }}] }}
  - {{ name: retry, router: flaky, members: [{{ upstream: bad, model: boom-500 }}, {{ upstream: big, model: gpt-big }}] }}
  - {{ name: retry400, router: flaky, members: [{{ upstream: bad, model: boom-400 }}, {{ upstream: big, model: gpt-big }}] }}
  - {{ name: deadfirst, router: deadfirst, members: [{{ upstream: dead, model: x }}, {{ upstream: big, model: gpt-big }}] }}
keys:
  - {{ name: vip, key: vip-secret-1234567890, priority: 100 }}
  - {{ name: low, key: low-secret-1234567890, priority: 50, max_concurrent: 1 }}
"""


VIP = {"authorization": "Bearer vip-secret-1234567890"}
LOW = {"authorization": "Bearer low-secret-1234567890"}


def chat(model="chat", text="hi", **extra):
    return {"model": model, "messages": [{"role": "user", "content": text}], **extra}


class Env:
    def __init__(self, upstream, client, app):
        self.upstream = upstream
        self.client = client
        self.app = app
        self.runtime = app.state.runtime
        self.scheduler = self.runtime.scheduler

    def hold(self, group: str, *, owner="hog", **kw):
        """Occupy slots directly on the scheduler, as if a long request were running."""
        waiter = self.scheduler.submit(
            self.runtime.groups[group],
            owner=owner,
            owner_limit=kw.get("owner_limit"),
            priority=1000,
            assessment=Assessment(),
        )
        return waiter.future.result()

    async def post(self, body, headers=VIP):
        return await self.client.post("/v1/chat/completions", json=body, headers=headers)

    def idle(self) -> bool:
        return all(v == 0 for v in self.scheduler.in_flight.values()) and (
            self.scheduler.queue_depth() == 0
        )


@pytest.fixture
async def env():
    async with fake_upstream() as upstream:
        app = create_service_app(parse_config(make_config(upstream.url)))
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://svc") as client:
            yield Env(upstream, client, app)
        await app.state.runtime.aclose()


# --------------------------------------------------------------- context fit


async def test_short_prompts_use_the_preferred_box_and_long_ones_move_on(env):
    short = await env.post(chat(text="hello"))
    assert short.headers["x-attorouter-upstream"] == "small"
    assert env.upstream.last["body"]["model"] == "llama-small"

    long = await env.post(chat(text="word " * 5000))  # ~8k tokens, small holds 4000
    assert long.status_code == 200
    assert long.headers["x-attorouter-upstream"] == "big"
    assert env.upstream.last["body"]["model"] == "gpt-big"
    assert env.idle()


async def test_the_output_budget_counts_towards_fit(env):
    r = await env.post(chat(text="hello", max_tokens=5000))
    assert r.headers["x-attorouter-upstream"] == "big"
    r = await env.post(chat(text="hello", max_tokens=50))
    assert r.headers["x-attorouter-upstream"] == "small"


async def test_nothing_could_ever_fit_is_a_fast_400_with_numbers(env):
    r = await env.post(chat("tiny", text="word " * 5000))
    assert r.status_code == 400
    error = r.json()["error"]
    assert error["code"] == "context_length_exceeded"
    # input room = 4000 − default_output 1024
    assert "2976" in error["message"] and "tiny" in error["message"]
    assert env.upstream.requests == [] and env.idle()


async def test_context_check_can_be_disabled_per_router(env):
    r = await env.post(chat("unchecked", text="word " * 5000))
    assert r.status_code == 200 and r.headers["x-attorouter-upstream"] == "small"


# ------------------------------------------------------------------ queueing


async def test_the_queued_column_gets_a_live_start_time_while_waiting(env):
    lease = env.hold("tiny")
    task = asyncio.create_task(env.post(chat("tiny")))
    await asyncio.sleep(0.15)
    (trace,) = env.runtime.monitor.active.values()
    assert trace.state == "queued" and trace.queued_since is not None and trace.queued_ms is None
    first = trace.queued_since
    await asyncio.sleep(0.05)
    assert trace.queued_since == first  # stamped once when it entered the queue
    lease.release()
    assert (await asyncio.wait_for(task, 2)).status_code == 200
    done = env.runtime.monitor.recent[-1]
    assert done.queued_ms is not None and done.queued_since is None


async def test_the_monitor_shows_an_estimated_prompt_size_while_queued(env):
    lease = env.hold("tiny")
    task = asyncio.create_task(env.post(chat("tiny", text="word " * 200)))
    await asyncio.sleep(0.15)
    assert not task.done() and env.scheduler.queue_depth() == 1
    (trace,) = env.runtime.monitor.active.values()
    assert trace.estimated and trace.prompt_tokens is not None and trace.prompt_tokens > 100
    lease.release()
    r = await asyncio.wait_for(task, 2)
    assert r.status_code == 200
    done = env.runtime.monitor.recent[-1]
    assert done.prompt_tokens == 7 and not done.estimated  # upstream usage replaces the estimate


async def test_requests_wait_for_a_slot_and_then_run(env):
    lease = env.hold("tiny")  # small's only slot
    task = asyncio.create_task(env.post(chat("tiny")))
    await asyncio.sleep(0.15)
    assert not task.done() and env.scheduler.queue_depth() == 1
    lease.release()
    r = await asyncio.wait_for(task, 2)
    assert r.status_code == 200 and r.headers["x-attorouter-upstream"] == "small"
    assert env.idle()


async def test_waiting_too_long_is_a_503_with_retry_after(env):
    env.hold("tiny")
    r = await env.post(chat("tiny"))
    assert r.status_code == 503 and r.json()["error"]["code"] == "queue_timeout"
    assert "retry-after" in r.headers
    assert env.upstream.requests == [] and env.scheduler.queue_depth() == 0


async def test_a_full_queue_is_a_429(env):
    env.hold("tiny")
    waiting = [asyncio.create_task(env.post(chat("tiny"))) for _ in range(5)]
    await asyncio.sleep(0.1)
    assert env.scheduler.queue_depth() == 5
    r = await env.post(chat("tiny"))
    assert r.status_code == 429 and r.json()["error"]["code"] == "queue_full"
    assert "retry-after" in r.headers
    await asyncio.gather(*waiting)  # they time out with 503


async def test_higher_priority_keys_go_first_regardless_of_arrival_order(env):
    lease = env.hold("tiny")
    low = asyncio.create_task(env.post(chat("tiny", text="low-one"), LOW))
    await asyncio.sleep(0.05)
    vip = asyncio.create_task(env.post(chat("tiny", text="vip-one"), VIP))
    await asyncio.sleep(0.05)
    lease.release()
    await asyncio.wait_for(asyncio.gather(low, vip), 3)
    order = [r["body"]["messages"][0]["content"] for r in env.upstream.requests]
    assert order == ["vip-one", "low-one"]


async def test_clients_may_lower_but_never_raise_their_priority(env):
    lease = env.hold("tiny")
    # low (50) tries to raise itself; vip (100) lowers itself to 1. Low should now win.
    bumped = asyncio.create_task(
        env.post(chat("tiny", text="low-one"), {**LOW, "x-attorouter-priority": "1000"})
    )
    await asyncio.sleep(0.05)
    demoted = asyncio.create_task(
        env.post(chat("tiny", text="vip-demoted"), {**VIP, "x-attorouter-priority": "1"})
    )
    await asyncio.sleep(0.05)
    lease.release()
    await asyncio.wait_for(asyncio.gather(bumped, demoted), 3)
    order = [r["body"]["messages"][0]["content"] for r in env.upstream.requests]
    assert order == ["low-one", "vip-demoted"]


async def test_invalid_priority_header_is_a_400(env):
    r = await env.post(chat(), {**VIP, "x-attorouter-priority": "high"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_priority"


async def test_key_concurrency_cap_queues_that_key_only(env):
    held = env.hold("retry", owner="low", owner_limit=1)  # 'low' already has one in flight
    blocked = asyncio.create_task(env.post(chat("chat", text="low-two"), LOW))
    await asyncio.sleep(0.1)
    assert not blocked.done()
    other = await env.post(chat("chat", text="vip-one"), VIP)  # other keys are unaffected
    assert other.status_code == 200
    held.release()
    assert (await asyncio.wait_for(blocked, 2)).status_code == 200


# ------------------------------------------------------------------- retries


async def test_a_5xx_before_the_first_byte_is_retried_on_another_member(env):
    r = await env.post(chat("retry"))
    assert r.status_code == 200
    assert r.headers["x-attorouter-upstream"] == "big"
    assert [q["body"]["model"] for q in env.upstream.requests] == ["boom-500", "gpt-big"]
    assert env.idle()
    text = env.app.state.runtime.metrics.render()
    failed = 'attorouter_upstream_failures_total{model="retry",reason="http_5xx",upstream="bad"}'
    assert f"{failed} 1" in text  # the retried attempt still counts against the upstream
    assert 'outcome="ok",router=' in text and 'upstream="big"} 1' in text


async def test_a_4xx_before_the_first_byte_is_retried_on_another_member(env):
    r = await env.post(chat("retry400"))
    assert r.status_code == 200
    assert r.headers["x-attorouter-upstream"] == "big"
    assert [q["body"]["model"] for q in env.upstream.requests] == ["boom-400", "gpt-big"]
    assert env.idle()
    text = env.app.state.runtime.metrics.render()
    failed = 'attorouter_upstream_failures_total{model="retry400",reason="http_4xx",upstream="bad"}'
    assert f"{failed} 1" in text
    # 4xx is not a health demotion: the first member stays healthy
    assert env.runtime.state_of("bad") == "healthy"


async def test_an_unreachable_upstream_is_retried_on_another_member():
    async with fake_upstream() as upstream:
        cfg = make_config(upstream.url, dead_url=f"http://127.0.0.1:{free_port()}")
        app = create_service_app(parse_config(cfg))
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://svc") as c:
            r = await c.post("/v1/chat/completions", json=chat("deadfirst"), headers=VIP)
        assert r.status_code == 200 and r.headers["x-attorouter-upstream"] == "big"
        assert app.state.runtime.scheduler.in_flight == {"small": 0, "big": 0, "bad": 0, "dead": 0}
        await app.state.runtime.aclose()


# ------------------------------------------------ real sockets: disconnects


async def test_a_client_leaving_the_queue_frees_its_spot_and_never_takes_a_slot():
    async with fake_upstream() as upstream:
        app = create_service_app(parse_config(make_config(upstream.url)))
        runtime = app.state.runtime
        port = free_port()
        async with serve_app(app, port):
            hog = runtime.scheduler.submit(
                runtime.groups["tiny"],
                owner="hog",
                owner_limit=None,
                priority=1000,
                assessment=Assessment(),
            ).future.result()
            async with httpx.AsyncClient(timeout=5) as client:
                task = asyncio.create_task(
                    client.post(
                        f"http://127.0.0.1:{port}/v1/chat/completions",
                        json=chat("tiny"),
                        headers=VIP,
                    )
                )
                for _ in range(100):
                    if runtime.scheduler.queue_depth() == 1:
                        break
                    await asyncio.sleep(0.02)
                assert runtime.scheduler.queue_depth() == 1
                task.cancel()  # the client gives up and drops the connection
                with pytest.raises(asyncio.CancelledError):
                    await task
            for _ in range(100):
                if runtime.scheduler.queue_depth() == 0:
                    break
                await asyncio.sleep(0.05)
            assert runtime.scheduler.queue_depth() == 0
            hog.release()
            await asyncio.sleep(0.1)
            assert upstream.requests == []  # nothing was ever sent upstream
            assert runtime.scheduler.in_flight["small"] == 0


async def test_slot_is_freed_when_a_streaming_client_disconnects():
    async with fake_upstream() as upstream:
        port = free_port()
        # the member's model name is what the fake upstream sees: make it the slow streamer
        cfg = make_config(upstream.url).replace("model: llama-small", "model: slow-stream")
        app = create_service_app(parse_config(cfg))
        runtime = app.state.runtime
        async with serve_app(app, port):
            async with (
                httpx.AsyncClient(timeout=5) as client,
                client.stream(
                    "POST",
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    json=chat("tiny", stream=True),
                    headers=VIP,
                ) as r,
            ):
                await anext(r.aiter_bytes())
                assert runtime.scheduler.in_flight["small"] == 1
            await asyncio.wait_for(upstream.stream_cancelled.wait(), 5)
            for _ in range(100):
                if runtime.scheduler.in_flight["small"] == 0:
                    break
                await asyncio.sleep(0.05)
            assert runtime.scheduler.in_flight["small"] == 0
