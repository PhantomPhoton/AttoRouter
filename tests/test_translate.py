import json

import pytest

from attorouter.config import parse_config
from attorouter.core.errors import ProxyError
from attorouter.core.usage import ResponseObserver
from attorouter.proxy import promptcache, translate
from attorouter.proxy.streams import AnthropicToOpenAI, JsonTranslator, OpenAIToAnthropic

# ------------------------------------------------------- OpenAI -> Anthropic


def to_anthropic(body, strict=True):
    return translate.openai_to_anthropic(body, default_max_tokens=4096, strict=strict)


def test_system_messages_become_top_level_system_and_turns_alternate():
    out = to_anthropic(
        {
            "model": "x",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "developer", "content": "no emoji"},
                {"role": "user", "content": "hi"},
                {"role": "user", "content": "again"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "bye"},
            ],
            "stop": "END",
            "temperature": 1.7,
            "user": "u1",
        }
    )
    assert [b["text"] for b in out["system"]] == ["be brief", "no emoji"]
    assert [m["role"] for m in out["messages"]] == ["user", "assistant", "user"]
    assert [b["text"] for b in out["messages"][0]["content"]] == ["hi", "again"]
    assert out["max_tokens"] == 4096 and out["stop_sequences"] == ["END"]
    assert out["temperature"] == 1.0 and out["metadata"] == {"user_id": "u1"}


def test_max_tokens_mapping():
    base = {"messages": [{"role": "user", "content": "x"}]}
    assert to_anthropic({**base, "max_completion_tokens": 50, "max_tokens": 9})["max_tokens"] == 50
    assert to_anthropic({**base, "max_tokens": 9})["max_tokens"] == 9


def test_images_data_uri_and_url():
    out = to_anthropic(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what?"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                        {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
                    ],
                }
            ]
        }
    )
    blocks = out["messages"][0]["content"]
    assert blocks[1]["source"] == {"type": "base64", "media_type": "image/png", "data": "AAAA"}
    assert blocks[2]["source"] == {"type": "url", "url": "https://x/y.png"}


def test_tools_round_trip_shapes():
    out = to_anthropic(
        {
            "messages": [
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "wx", "arguments": '{"city":"Oslo"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "rain"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "wx",
                        "description": "d",
                        "parameters": {"type": "object"},
                    },
                }
            ],
            "tool_choice": "required",
        }
    )
    assistant, result = out["messages"][1], out["messages"][2]
    assert assistant["content"] == [
        {"type": "tool_use", "id": "call_1", "name": "wx", "input": {"city": "Oslo"}}
    ]
    assert result["role"] == "user"
    assert result["content"] == [
        {"type": "tool_result", "tool_use_id": "call_1", "content": "rain"}
    ]
    assert out["tools"] == [{"name": "wx", "description": "d", "input_schema": {"type": "object"}}]
    assert out["tool_choice"] == {"type": "any"}


def test_unsupported_features_are_rejected_in_one_message_unless_lenient():
    body = {
        "messages": [{"role": "user", "content": "x"}],
        "n": 2,
        "logprobs": True,
        "seed": 4,
    }
    with pytest.raises(ProxyError) as caught:
        to_anthropic(body)
    assert caught.value.status == 400 and caught.value.code == "unsupported_feature"
    for what in ("n > 1", "logprobs", "seed"):
        assert what in caught.value.message
    # lenient mode drops the droppable ones, but n > 1 can never be honoured
    with pytest.raises(ProxyError):
        to_anthropic(body, strict=False)
    del body["n"]
    assert to_anthropic(body, strict=False)["messages"]


def test_harmless_openai_fields_are_accepted():
    out = to_anthropic(
        {
            "messages": [{"role": "user", "content": "x"}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "n": 1,
            "response_format": {"type": "text"},
            "store": False,
        }
    )
    assert out["stream"] is True


# ------------------------------------------------------- Anthropic -> OpenAI


def to_openai(body, strict=True):
    return translate.anthropic_to_openai(body, strict=strict)


def test_anthropic_request_to_openai():
    out = to_openai(
        {
            "model": "x",
            "max_tokens": 100,
            "system": [{"type": "text", "text": "be brief"}],
            "stop_sequences": ["END"],
            "messages": [
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "checking"},
                        {"type": "tool_use", "id": "t1", "name": "wx", "input": {"c": 1}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": "rain"},
                        {"type": "text", "text": "thanks"},
                    ],
                },
            ],
            "tools": [{"name": "wx", "description": "d", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "tool", "name": "wx"},
        }
    )
    roles = [m["role"] for m in out["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "user"]
    assert out["messages"][2]["tool_calls"][0]["function"] == {
        "name": "wx",
        "arguments": '{"c": 1}',
    }
    assert out["messages"][3] == {"role": "tool", "tool_call_id": "t1", "content": "rain"}
    assert out["stop"] == ["END"] and out["max_tokens"] == 100
    assert out["tool_choice"] == {"type": "function", "function": {"name": "wx"}}


def test_extended_thinking_and_server_tools_are_rejected():
    base = {"max_tokens": 5, "messages": [{"role": "user", "content": "x"}]}
    with pytest.raises(ProxyError, match="extended thinking"):
        to_openai({**base, "thinking": {"type": "enabled", "budget_tokens": 1024}})
    with pytest.raises(ProxyError, match="server tool"):
        to_openai({**base, "tools": [{"type": "web_search_20250305", "name": "web_search"}]})
    assert to_openai({**base, "thinking": {"type": "disabled"}})["messages"]


# --------------------------------------------------------------- JSON replies


def test_anthropic_message_to_openai_with_cache_usage_and_tool():
    out = translate.anthropic_message_to_openai(
        {
            "id": "msg_9",
            "model": "claude",
            "content": [
                {"type": "text", "text": "hi"},
                {"type": "tool_use", "id": "t", "name": "wx", "input": {"a": 1}},
            ],
            "stop_reason": "tool_use",
            "usage": {
                "input_tokens": 10,
                "cache_read_input_tokens": 4,
                "cache_creation_input_tokens": 2,
                "output_tokens": 5,
            },
        }
    )
    choice = out["choices"][0]
    assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] == "hi"
    assert choice["message"]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'
    assert out["usage"] == {
        "prompt_tokens": 16,
        "completion_tokens": 5,
        "total_tokens": 21,
        "prompt_tokens_details": {"cached_tokens": 4},
    }


def test_openai_response_to_anthropic():
    out = translate.openai_response_to_anthropic(
        {
            "id": "chatcmpl-1",
            "choices": [{"message": {"content": "yo"}, "finish_reason": "length"}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 6},
            },
        },
        "m",
    )
    assert out["content"] == [{"type": "text", "text": "yo"}] and out["stop_reason"] == "max_tokens"
    assert out["usage"]["input_tokens"] == 4 and out["usage"]["cache_read_input_tokens"] == 6


def test_error_shapes():
    assert translate.anthropic_error_body(529, "busy") == {
        "type": "error",
        "error": {"type": "overloaded_error", "message": "busy"},
    }
    openai = translate.anthropic_error_to_openai(
        429, {"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}}
    )
    assert openai["error"]["message"] == "slow" and openai["error"]["type"] == "rate_limit_error"
    back = translate.openai_error_to_anthropic(500, {"error": {"message": "kaboom"}})
    assert back["error"]["message"] == "kaboom" and back["error"]["type"] == "api_error"


# ------------------------------------------------------------------ streaming


def sse_events(data: bytes):
    events = []
    for block in data.decode().split("\n\n"):
        if not block.strip():
            continue
        payload = block.split("data: ", 1)[1]
        events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


def ev(name, data):
    return f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n".encode()


ANTHROPIC_STREAM = [
    ev(
        "message_start",
        {"message": {"id": "msg_1", "usage": {"input_tokens": 10, "output_tokens": 1}}},
    ),
    ev("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
    ev("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "Hel"}}),
    ev("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "lo"}}),
    ev("content_block_stop", {"index": 0}),
    ev(
        "content_block_start",
        {"index": 1, "content_block": {"type": "tool_use", "id": "t1", "name": "wx", "input": {}}},
    ),
    ev(
        "content_block_delta",
        {"index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"a"'}},
    ),
    ev(
        "content_block_delta",
        {"index": 1, "delta": {"type": "input_json_delta", "partial_json": ": 1}"}},
    ),
    ev("content_block_stop", {"index": 1}),
    ev("message_delta", {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 7}}),
    ev("message_stop", {}),
]


def run(translator, chunks, split=None):
    out = b""
    data = b"".join(chunks)
    pieces = [data[i : i + split] for i in range(0, len(data), split)] if split else chunks
    for piece in pieces:
        out += translator.feed(piece)
    return out + translator.finish()


@pytest.mark.parametrize("split", [None, 7])
def test_anthropic_stream_to_openai_chunks(split):
    out = sse_events(run(AnthropicToOpenAI("m", include_usage=True), ANTHROPIC_STREAM, split))
    assert out[-1] == "[DONE]"
    chunks = out[:-1]
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
    assert text == "Hello"
    calls = [
        c["choices"][0]["delta"]["tool_calls"][0]
        for c in chunks
        if c["choices"] and "tool_calls" in c["choices"][0]["delta"]
    ]
    assert (
        calls[0]["id"] == "t1" and calls[0]["function"]["name"] == "wx" and calls[0]["index"] == 0
    )
    assert "".join(c["function"]["arguments"] for c in calls) == '{"a": 1}'
    finishes = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]]
    assert finishes[-1] == "tool_calls"
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["prompt_tokens"] == 10
    assert chunks[-1]["usage"]["completion_tokens"] == 7


def test_usage_chunk_only_when_asked():
    out = sse_events(run(AnthropicToOpenAI("m", include_usage=False), ANTHROPIC_STREAM))
    assert not any(isinstance(c, dict) and "usage" in c for c in out)


def test_anthropic_stream_error_event_becomes_openai_error():
    chunks = [ev("error", {"error": {"type": "overloaded_error", "message": "busy"}})]
    out = sse_events(run(AnthropicToOpenAI("m", include_usage=False), chunks))
    assert out[0]["error"]["message"] == "busy"


def oa(delta=None, finish=None, usage=None):
    chunk = {
        "choices": [{"delta": delta or {}, "finish_reason": finish}] if delta is not None else []
    }
    if usage:
        chunk["usage"] = usage
    return f"data: {json.dumps(chunk)}\n\n".encode()


def test_openai_stream_to_anthropic_events():
    chunks = [
        oa({"role": "assistant", "content": ""}),
        oa({"content": "Hel"}),
        oa({"content": "lo"}),
        oa({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "wx", "arguments": ""}}]}),
        oa({"tool_calls": [{"index": 0, "function": {"arguments": '{"a":1}'}}]}),
        oa({}, "tool_calls"),
        oa(
            None,
            usage={
                "prompt_tokens": 9,
                "completion_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": 3},
            },
        ),
        b"data: [DONE]\n\n",
    ]
    out = sse_events(run(OpenAIToAnthropic("m"), chunks))
    kinds = [e["type"] for e in out]
    assert kinds[0] == "message_start" and kinds[-2:] == ["message_delta", "message_stop"]
    starts = [e["content_block"]["type"] for e in out if e["type"] == "content_block_start"]
    assert starts == ["text", "tool_use"]
    assert kinds.count("content_block_stop") == 2
    text = "".join(e["delta"].get("text", "") for e in out if e["type"] == "content_block_delta")
    assert text == "Hello"
    final = out[-2]
    assert final["delta"]["stop_reason"] == "tool_use"
    assert final["usage"]["input_tokens"] == 6 and final["usage"]["cache_read_input_tokens"] == 3
    assert final["usage"]["output_tokens"] == 4
    # the blocks are numbered consecutively
    assert [e["index"] for e in out if e["type"] == "content_block_start"] == [0, 1]


def test_openai_stream_without_done_is_still_closed_properly():
    out = sse_events(run(OpenAIToAnthropic("m"), [oa({"content": "x"}), oa({}, "stop")]))
    assert out[-1]["type"] == "message_stop" and out[-2]["delta"]["stop_reason"] == "end_turn"


def test_json_translator_buffers_then_converts_and_survives_garbage():
    t = JsonTranslator(lambda d: {"wrapped": d})
    assert t.feed(b'{"a":') == b"" and t.feed(b"1}") == b""
    assert json.loads(t.finish()) == {"wrapped": {"a": 1}}
    t = JsonTranslator(lambda d: d)
    t.feed(b"not json")
    assert t.finish() == b"not json"


def test_observer_reads_anthropic_streams_and_json():
    texts = []
    obs = ResponseObserver(
        sse=True,
        want_text=True,
        on_text=lambda t, c, r: texts.append((t, c, r)),
        dialect="anthropic",
    )
    for chunk in ANTHROPIC_STREAM:
        obs.feed(chunk)
    obs.finish()
    assert obs.usage.prompt_tokens == 10 and obs.usage.completion_tokens == 7
    assert obs.finish_reason == "tool_use"
    assert "".join(t for t, _, _ in texts if t) == "Hello"
    assert any(c and c[0].get("id") == "t1" for _, c, _ in texts)

    obs = ResponseObserver(sse=False, dialect="anthropic")
    obs.feed(
        json.dumps(
            {
                "content": [{"type": "text", "text": "abc"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 3, "cache_read_input_tokens": 2, "output_tokens": 1},
            }
        ).encode()
    )
    obs.finish()
    assert (obs.usage.prompt_tokens, obs.usage.cached_tokens) == (5, 2)
    assert obs.finish_reason == "end_turn" and obs.json_text_chars == 3


# --------------------------------------------------------------- prompt caching


def cache_cfg(extra="enabled: true"):
    text = f"""
upstreams:
  - {{ name: a, type: openai, base_url: "http://a.test/v1", max_concurrent: 1 }}
routers:
  r:
    prompt_cache: {{ {extra} }}
    tiers: [ {{ upstreams: [a] }} ]
models: [ {{ name: m, router: r, members: [a] }} ]
"""
    return parse_config(text).config


def upstream(kind, url, **fields):
    extra = "".join(f", {k}: {v}" for k, v in fields.items())
    text = f"""
upstreams:
  - {{ name: a, type: {kind}, base_url: "{url}", max_concurrent: 1{extra} }}
routers:
  r: {{ tiers: [ {{ upstreams: [a] }} ] }}
models: [ {{ name: m, router: r, members: [a] }} ]
"""
    return parse_config(text).config.upstreams[0]


def test_style_resolution():
    assert promptcache.resolve_style(upstream("anthropic", "https://x"), "claude") == "anthropic"
    assert (
        promptcache.resolve_style(upstream("openai", "https://api.openai.com/v1"), "gpt")
        == "openai"
    )
    assert promptcache.resolve_style(upstream("openai", "http://llama.lan/v1"), "llama") == "none"
    assert (
        promptcache.resolve_style(upstream("openai", "http://gw/v1"), "anthropic/claude-x")
        == "anthropic"
    )
    assert promptcache.resolve_style(upstream("ollama", "http://o"), "claude") == "none"
    forced = upstream("openai", "http://gw/v1", cache_style="anthropic")
    assert promptcache.resolve_style(forced, "llama") == "anthropic"


def test_anthropic_cache_control_native_marks_system_and_last_message_only():
    cfg = cache_cfg().routers["r"].prompt_cache
    body = {
        "system": "rules",
        "messages": [
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": [{"type": "text", "text": "two"}]},
            {"role": "user", "content": "three"},
        ],
    }
    out = promptcache.apply_anthropic(body, cfg, native=True)
    assert out["system"] == [
        {"type": "text", "text": "rules", "cache_control": {"type": "ephemeral"}}
    ]
    assert out["messages"][2]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert out["messages"][0]["content"] == "one"  # untouched
    assert body["system"] == "rules"  # the input is never mutated


def test_anthropic_cache_control_respects_client_markers_and_ttl():
    cfg = cache_cfg("enabled: true, anthropic: { ttl: 1h }").routers["r"].prompt_cache
    marked = {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "x", "cache_control": {"type": "ephemeral"}}],
            }
        ]
    }
    assert promptcache.apply_anthropic(marked, cfg, native=True) is marked
    out = promptcache.apply_anthropic(
        {"messages": [{"role": "user", "content": "x"}]}, cfg, native=True
    )
    assert out["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_anthropic_cache_control_for_openai_format_gateways():
    cfg = cache_cfg().routers["r"].prompt_cache
    body = {"messages": [{"role": "system", "content": "rules"}, {"role": "user", "content": "q"}]}
    out = promptcache.apply_anthropic(body, cfg, native=False)
    assert out["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert out["messages"][1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "system" not in out


def test_openai_style_system_first_and_cache_key():
    cfg = (
        cache_cfg(
            "enabled: true, openai: { system_first: true, cache_key: session, retention: 24h }"
        )
        .routers["r"]
        .prompt_cache
    )
    body = {
        "messages": [
            {"role": "user", "content": "a"},
            {"role": "system", "content": "s"},
            {"role": "user", "content": "b"},
        ]
    }
    out = promptcache.apply_openai(body, cfg, session="sess", router_key="r:m")
    assert [m["content"] for m in out["messages"]] == ["s", "a", "b"]
    assert out["prompt_cache_key"] == "sess" and out["prompt_cache_retention"] == "24h"
    keep = promptcache.apply_openai(
        {**body, "prompt_cache_key": "mine"}, cfg, session="sess", router_key="r"
    )
    assert keep["prompt_cache_key"] == "mine"
    assert "prompt_cache_key" not in promptcache.apply_openai(
        body, cfg, session=None, router_key="r"
    )


def test_apply_does_nothing_when_disabled_or_unsupported():
    cfg = cache_cfg().routers["r"].prompt_cache
    plain = upstream("openai", "http://llama.lan/v1")
    body = {"messages": [{"role": "user", "content": "x"}]}
    out, style = promptcache.apply(
        body, upstream=plain, model="llama", cfg=cfg, session=None, router_key="r"
    )
    assert out is body and style == "none"
    off = cache_cfg("enabled: false").routers["r"].prompt_cache
    claude = upstream("anthropic", "https://x")
    out, style = promptcache.apply(
        body, upstream=claude, model="claude", cfg=off, session=None, router_key="r"
    )
    assert out is body and style == "none"
