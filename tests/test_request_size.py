"""Per-router ``max_request_size`` and the held-body budget it sets with ``queue.max_depth``."""

import httpx
import pytest

from attorouter.config import parse_config
from attorouter.config.schema import Router
from attorouter.config.types import parse_size
from attorouter.service import create_service_app

from .support import fake_upstream

AUTH = {"authorization": "Bearer kitchen-secret-123456"}
MB = 1024 * 1024


def config(url: str, router: str = "") -> str:
    return f"""
upstreams:
  - {{ name: dead, type: openai, base_url: "http://127.0.0.1:9/v1", max_concurrent: 2, health: {{ probe: none }} }}
  - {{ name: local, type: openai, base_url: "{url}/v1", max_concurrent: 2, health: {{ probe: none }} }}
routers:
  loc:
    tiers: [ {{ upstreams: [local] }} ]
{router}
  failover:
    tiers: [ {{ upstreams: [dead] }}, {{ upstreams: [local] }} ]
keys:
  - {{ name: kitchen, key: kitchen-secret-123456, priority: 100 }}
models:
  - {{ name: chatty, router: loc, members: [ {{ upstream: local, model: llama-real }} ] }}
  - {{ name: whisper, router: loc, kind: transcription, members: [ {{ upstream: local, model: whisper-large }} ] }}
  - {{ name: spare, router: failover, kind: transcription, members: [ {{ upstream: dead, model: w1 }}, {{ upstream: local, model: whisper-large }} ] }}
"""


class Env:
    def __init__(self, fake, client, app):
        self.fake, self.client, self.app = fake, client, app
        self.runtime = app.state.runtime


async def serve(router: str = ""):
    async with fake_upstream() as fake:
        app = create_service_app(parse_config(config(fake.url, router)))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://s"
        ) as client:
            try:
                yield Env(fake, client, app)
            finally:
                await app.state.runtime.aclose()


def chat(text: str = "hi") -> dict:
    return {"model": "chatty", "messages": [{"role": "user", "content": text}]}


def test_sizes_parse_with_binary_units():
    assert parse_size("64MB") == 64 * MB
    assert parse_size("64 MiB") == 64 * MB
    assert parse_size("512kb") == 512 * 1024
    assert parse_size("1GB") == 1024 * MB
    assert parse_size(2048) == 2048
    for bad in (0, -1, True, "lots", "1TB", 1.5):
        with pytest.raises(ValueError):
            parse_size(bad)


def test_router_defaults_and_budget():
    router = Router.model_validate({"tiers": [{"upstreams": ["a"]}]})
    assert router.max_request_size == 64 * MB
    assert router.buffer_budget == 200 * 64 * MB
    small = Router.model_validate(
        {"tiers": [{"upstreams": ["a"]}], "queue": {"max_depth": 4}, "max_request_size": "8MB"}
    )
    assert small.max_request_size == 8 * MB
    assert small.buffer_budget == 32 * MB


async def test_a_body_over_the_routers_limit_is_refused():
    async for env in serve("    max_request_size: 1KB"):
        ok = await env.client.post("/v1/chat/completions", json=chat(), headers=AUTH)
        assert ok.status_code == 200
        r = await env.client.post("/v1/chat/completions", json=chat("x" * 2000), headers=AUTH)
        assert r.status_code == 413 and r.json()["error"]["code"] == "request_too_large"
        assert "1KB" in r.json()["error"]["message"]
        up = await env.client.post(
            "/v1/audio/transcriptions",
            data={"model": "whisper"},
            files={"file": ("a.wav", b"F" * 3000, "audio/wav")},
            headers=AUTH,
        )
        assert up.status_code == 413 and up.json()["error"]["code"] == "request_too_large"
        assert env.runtime.buffer_budget.held("loc") == 0


async def test_held_bodies_are_released_after_the_response():
    async for env in serve():
        r = await env.client.post("/v1/chat/completions", json=chat(), headers=AUTH)
        assert r.status_code == 200
        up = await env.client.post(
            "/v1/audio/transcriptions",
            data={"model": "whisper"},
            files={"file": ("a.wav", b"F" * 3000, "audio/wav")},
            headers=AUTH,
        )
        assert up.status_code == 200
        assert env.runtime.buffer_budget.held("loc") == 0


async def test_the_budget_is_queue_depth_times_max_request_size():
    async for env in serve("    max_request_size: 4KB\n    queue: { max_depth: 2 }"):
        budget = env.runtime.buffer_budget
        filler = budget.take("loc", 8 * 1024 - 10, 8 * 1024)
        r = await env.client.post("/v1/chat/completions", json=chat(), headers=AUTH)
        assert r.status_code == 429 and r.json()["error"]["code"] == "request_buffer_full"
        assert r.headers["retry-after"] == "5"
        filler.release()
        r = await env.client.post("/v1/chat/completions", json=chat(), headers=AUTH)
        assert r.status_code == 200
        assert budget.held("loc") == 0


async def test_a_failed_upload_is_retried_on_another_upstream():
    async for env in serve():
        audio = bytes(range(256)) * 20
        r = await env.client.post(
            "/v1/audio/transcriptions",
            data={"model": "spare"},
            files={"file": ("a.wav", audio, "audio/wav")},
            headers=AUTH,
        )
        assert r.status_code == 200 and r.json() == {"text": "hello world"}
        raw = env.fake.last["body"]
        assert b'name="model"\r\n\r\nwhisper-large\r\n' in raw and audio in raw
        assert env.runtime.buffer_budget.held("failover") == 0
