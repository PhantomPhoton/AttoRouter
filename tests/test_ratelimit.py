import httpx
import pytest

from attorouter.config import parse_config
from attorouter.config.schema import AccessKey
from attorouter.core.ratelimit import RateLimited, RateLimiter, Window
from attorouter.service import create_service_app

from .support import fake_upstream

A = {"authorization": "Bearer key-a-123456789"}
B = {"authorization": "Bearer key-b-123456789"}
C = {"authorization": "Bearer key-c-123456789"}


def key(**limits) -> AccessKey:
    return AccessKey(name="k", key="secret", rate_limit=limits or None)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


# ------------------------------------------------------------------ units


def test_window_slides_and_reports_when_it_frees_up():
    window = Window(60, 1)
    for t in (0, 10, 20):
        window.add(t, 1)
    assert window.total(30) == 3
    assert window.retry_after(30, 3) == 30  # the request at t=0 leaves at t=60
    assert window.total(60) == 2 and window.total(200) == 0


def test_requests_per_minute_blocks_then_recovers():
    clock, limiter = Clock(), None
    limiter = RateLimiter(clock)
    k = key(requests_per_minute=2)
    limiter.configure([k])
    limiter.check(k)
    limiter.check(k)
    with pytest.raises(RateLimited) as caught:
        limiter.check(k)
    assert caught.value.status == 429 and caught.value.limit == "requests_per_minute"
    assert int(caught.value.headers["retry-after"]) >= 1
    clock.now += 61
    limiter.check(k)


def test_token_limits_apply_after_requests_are_charged():
    clock = Clock()
    limiter = RateLimiter(clock)
    k = key(tokens_per_minute=100)
    limiter.configure([k])
    limiter.check(k)
    limiter.charge("k", 150)  # one request may overshoot
    with pytest.raises(RateLimited) as caught:
        limiter.check(k)
    assert caught.value.limit == "tokens_per_minute"
    clock.now += 61
    limiter.check(k)


def test_a_rejected_request_does_not_use_up_the_request_budget():
    limiter = RateLimiter(Clock())
    k = key(requests_per_minute=1, tokens_per_minute=10)
    limiter.configure([k])
    limiter.check(k)
    limiter.charge("k", 50)
    for _ in range(3):
        with pytest.raises(RateLimited):
            limiter.check(k)
    assert limiter.usage(k)["requests_per_minute"]["used"] == 1


def test_counts_survive_a_reconfigure_and_vanish_with_the_limit():
    limiter = RateLimiter(Clock())
    k = key(requests_per_minute=5)
    limiter.configure([k])
    limiter.check(k)
    limiter.configure([k])
    assert limiter.usage(k)["requests_per_minute"]["used"] == 1
    limiter.configure([AccessKey(name="k", key="secret")])
    assert limiter.usage(AccessKey(name="k", key="secret")) is None


# ------------------------------------------------------------------ over HTTP


def config(url: str) -> str:
    return f"""
upstreams:
  - {{ name: local, type: openai, base_url: "{url}/v1", max_concurrent: 4, health: {{ probe: none }} }}
routers:
  r: {{ tiers: [ {{ upstreams: [local] }} ] }}
keys:
  - {{ name: a, key: key-a-123456789, rate_limit: {{ requests_per_minute: 2 }} }}
  - {{ name: b, key: key-b-123456789, rate_limit: {{ tokens_per_minute: 5 }} }}
  - {{ name: c, key: key-c-123456789 }}
models:
  - {{ name: llama, router: r, members: [ {{ upstream: local, model: llama-real }} ] }}
"""


@pytest.fixture
async def env():
    async with fake_upstream() as fake:
        app = create_service_app(parse_config(config(fake.url)))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://s"
        ) as client:
            env = type("Env", (), {})()
            env.fake, env.client, env.app = fake, client, app
            yield env
        await app.state.runtime.aclose()


BODY = {"model": "llama", "messages": [{"role": "user", "content": "hi"}]}


async def test_the_third_request_in_a_minute_is_refused_with_retry_after(env):
    for _ in range(2):
        assert (
            await env.client.post("/v1/chat/completions", json=BODY, headers=A)
        ).status_code == 200
    r = await env.client.post("/v1/chat/completions", json=BODY, headers=A)
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
    assert r.json()["error"]["code"] == "rate_limit_exceeded"
    assert r.json()["error"]["type"] == "rate_limit_error"
    assert len(env.fake.requests) == 2  # the refused one never reached an upstream


async def test_limits_are_per_key(env):
    for _ in range(3):
        assert (
            await env.client.post("/v1/chat/completions", json=BODY, headers=C)
        ).status_code == 200


async def test_token_limit_charges_the_finished_request(env):
    first = await env.client.post("/v1/chat/completions", json=BODY, headers=B)
    assert first.status_code == 200  # 9 tokens used against a limit of 5
    second = await env.client.post("/v1/chat/completions", json=BODY, headers=B)
    assert second.status_code == 429 and "tokens per minute" in second.json()["error"]["message"]


async def test_anthropic_clients_get_anthropic_shaped_limit_errors(env):
    for _ in range(2):
        await env.client.post("/v1/chat/completions", json=BODY, headers=A)
    r = await env.client.post(
        "/v1/messages",
        json={"model": "llama", "max_tokens": 5, "messages": [{"role": "user", "content": "x"}]},
        headers={"x-api-key": "key-a-123456789", "anthropic-version": "2023-06-01"},
    )
    assert r.status_code == 429 and r.json()["error"]["type"] == "rate_limit_error"


async def test_refusals_show_in_metrics_and_stats(env):
    for _ in range(3):
        await env.client.post("/v1/chat/completions", json=BODY, headers=A)
    metrics = env.app.state.runtime.metrics.render([])
    assert 'attorouter_rate_limited_total{key="a",limit="requests_per_minute"} 1' in metrics


async def test_series_that_have_not_happened_yet_are_reported_at_zero(env):
    text = env.app.state.runtime.metrics.render([])
    assert 'attorouter_rate_limited_total{key="a",limit="requests_per_minute"} 0' in text
    assert 'attorouter_upstream_probes_total{result="failed",upstream="local"} 0' in text
    assert (
        'attorouter_upstream_failures_total{model="llama",reason="timeout",upstream="local"} 0'
        in text
    )
    assert (
        'attorouter_requests_total{key="a",model="llama",outcome="ok",router="r",upstream="local"} 0'
        in text
    )
    assert 'attorouter_queue_wait_seconds_count{model="llama"} 0' in text
    await env.client.post("/v1/chat/completions", json=BODY, headers=A)
    after = env.app.state.runtime.metrics.render([])
    assert (
        'attorouter_requests_total{key="a",model="llama",outcome="ok",router="r",upstream="local"} 1'
        in after
    )
