"""Rerank, audio transcription and speech, and the model-group `kind` check."""

import httpx
import pytest

from attorouter.config import parse_config
from attorouter.proxy.upload import find_field, read_upload
from attorouter.service import create_service_app

from .support import fake_upstream
from .test_anthropic import total

AUTH = {"authorization": "Bearer kitchen-secret-123456"}


def config(url: str) -> str:
    return f"""
upstreams:
  - name: local
    type: openai
    base_url: "{url}/v1"
    max_concurrent: 4
    health: {{ probe: none }}
  - name: claude
    type: anthropic
    base_url: "{url}"
    api_key: ant-secret
    max_concurrent: 2
    health: {{ probe: none }}
routers:
  loc:
    tiers: [ {{ upstreams: [local] }} ]
  anth:
    tiers: [ {{ upstreams: [claude] }} ]
keys:
  - {{ name: kitchen, key: kitchen-secret-123456, priority: 100 }}
models:
  - {{ name: reranker, router: loc, kind: rerank, members: [ {{ upstream: local, model: rerank-real }} ] }}
  - {{ name: whisper, router: loc, kind: transcription, members: [ {{ upstream: local, model: whisper-large }} ] }}
  - {{ name: painter, router: loc, kind: image, members: [ {{ upstream: local, model: flux }} ] }}
  - {{ name: voice, router: loc, kind: speech, members: [ {{ upstream: local, model: kokoro }} ] }}
  - {{ name: chatty, router: loc, kind: chat, members: [ {{ upstream: local, model: llama-real }} ] }}
  - {{ name: claude-rerank, router: anth, members: [ {{ upstream: claude, model: claude-real }} ] }}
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


# ------------------------------------------------------------------ rerank


async def test_rerank_is_passed_through_with_the_member_model(env):
    r = await env.client.post(
        "/v1/rerank",
        json={"model": "reranker", "query": "q", "documents": ["a", "b"]},
        headers=AUTH,
    )
    assert r.status_code == 200
    assert r.json()["results"][0] == {"index": 1, "relevance_score": 0.9}
    sent = env.fake.last
    assert sent["path"] == "/v1/rerank"
    assert sent["body"] == {"model": "rerank-real", "query": "q", "documents": ["a", "b"]}


async def test_rerank_usage_is_counted_from_total_tokens(env):
    await env.client.post(
        "/v1/rerank", json={"model": "reranker", "query": "q", "documents": ["a"]}, headers=AUTH
    )
    assert total(env.app.state.runtime.stats.raw(), "prompt_tokens") >= 9


async def test_a_group_of_the_wrong_kind_is_refused_before_any_upstream_call(env):
    r = await env.client.post(
        "/v1/chat/completions",
        json={"model": "reranker", "messages": [{"role": "user", "content": "hi"}]},
        headers=AUTH,
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "model_kind_mismatch"
    r = await env.client.post(
        "/v1/rerank", json={"model": "chatty", "query": "q", "documents": []}, headers=AUTH
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "model_kind_mismatch"
    assert env.fake.requests == []


async def test_rerank_cannot_reach_an_anthropic_upstream(env):
    r = await env.client.post(
        "/v1/rerank",
        json={"model": "claude-rerank", "query": "q", "documents": ["a"]},
        headers=AUTH,
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_endpoint"


# ------------------------------------------------------------------ audio


async def test_transcription_streams_the_upload_and_rewrites_only_the_model(env):
    audio = bytes(range(256)) * 40
    r = await env.client.post(
        "/v1/audio/transcriptions",
        data={"model": "whisper", "language": "en"},
        files={"file": ("a.wav", audio, "audio/wav")},
        headers=AUTH,
    )
    assert r.status_code == 200 and r.json() == {"text": "hello world"}
    sent = env.fake.last
    assert sent["path"] == "/v1/audio/transcriptions"
    raw = sent["body"]
    assert b'name="model"\r\n\r\nwhisper-large\r\n' in raw
    assert b'name="language"\r\n\r\nen\r\n' in raw
    assert audio in raw
    assert int(sent["headers"]["content-length"]) == len(raw)
    assert sent["headers"]["content-type"].startswith("multipart/form-data; boundary=")


async def test_transcription_works_when_the_file_comes_before_the_model(env):
    boundary = "XBOUNDARY"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="a.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode()
    body += b"RIFFdata" * 100
    body += (
        f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\nwhisper\r\n'
        f"--{boundary}--\r\n"
    ).encode()
    r = await env.client.post(
        "/v1/audio/transcriptions",
        content=body,
        headers={**AUTH, "content-type": f"multipart/form-data; boundary={boundary}"},
    )
    assert r.status_code == 200
    raw = env.fake.last["body"]
    assert b"\r\n\r\nwhisper-large\r\n" in raw and b"RIFFdata" * 100 in raw


async def test_transcription_without_a_model_is_a_clear_error(env):
    r = await env.client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"x", "audio/wav")},
        headers=AUTH,
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "missing_model"
    r = await env.client.post("/v1/audio/transcriptions", json={"model": "whisper"}, headers=AUTH)
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_content_type"
    assert env.fake.requests == []


async def test_transcription_refuses_the_wrong_kind(env):
    r = await env.client.post(
        "/v1/audio/transcriptions",
        data={"model": "voice"},
        files={"file": ("a.wav", b"x", "audio/wav")},
        headers=AUTH,
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "model_kind_mismatch"


async def test_speech_returns_the_audio_bytes_untouched(env):
    r = await env.client.post(
        "/v1/audio/speech",
        json={"model": "voice", "input": "hello", "voice": "af"},
        headers=AUTH,
    )
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav" and r.content == b"RIFF....fakeaudio"
    assert env.fake.last["body"] == {"model": "kokoro", "input": "hello", "voice": "af"}


# ------------------------------------------------------------------ images


async def test_image_generation_is_passed_through_and_counts_tokens(env):
    r = await env.client.post(
        "/v1/images/generations",
        json={"model": "painter", "prompt": "a cat", "size": "512x512"},
        headers=AUTH,
    )
    assert r.status_code == 200 and len(r.json()["data"][0]["b64_json"]) == 4000
    assert env.fake.last["path"] == "/v1/images/generations"
    assert env.fake.last["body"] == {"model": "flux", "prompt": "a cat", "size": "512x512"}
    raw = env.app.state.runtime.stats.raw()
    assert total(raw, "prompt_tokens") >= 12 and total(raw, "completion_tokens") >= 1056


async def test_image_endpoint_respects_kind_and_upstream_type(env):
    r = await env.client.post(
        "/v1/images/generations", json={"model": "chatty", "prompt": "x"}, headers=AUTH
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "model_kind_mismatch"
    r = await env.client.post(
        "/v1/images/generations", json={"model": "claude-rerank", "prompt": "x"}, headers=AUTH
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_endpoint"


# ------------------------------------------------------------------ multipart parsing


def multipart(*parts: tuple[str, bytes], boundary: str = "B") -> bytes:
    out = b""
    for name, value in parts:
        out += f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
        out += value + b"\r\n"
    return out + f"--{boundary}--\r\n".encode()


def test_find_field_needs_the_whole_part():
    body = multipart(("a", b"1"), ("model", b"whisper"))
    span = find_field(bytearray(body), b"B", "model")
    assert span is not None and body[span[0] : span[1]] == b"whisper"
    assert find_field(bytearray(body[: body.index(b"whisper") + 3]), b"B", "model") is None


def test_find_field_ignores_a_file_part_with_the_same_name():
    body = (
        b'--B\r\nContent-Disposition: form-data; name="model"; filename="x"\r\n\r\nnope\r\n'
        b"--B--\r\n"
    )
    assert find_field(bytearray(body), b"B", "model") is None


async def test_upload_reads_only_as_far_as_the_model_field():
    body = multipart(("model", b"m1"), ("file", b"F" * 5000))

    async def stream():
        for i in range(0, len(body), 64):
            yield body[i : i + 64]

    upload = await read_upload(stream(), "multipart/form-data; boundary=B", len(body))
    assert upload.model == "m1" and not upload.complete
    sent = b"".join([c async for c in upload.chunks("a-longer-model-name")])
    assert sent == body.replace(b"m1", b"a-longer-model-name", 1)
    assert len(sent) == upload.length_for("a-longer-model-name")
    assert not upload.replayable
