import json

from attorouter.core.usage import MAX_JSON_BODY, ResponseObserver, parse_usage, split_events


def event(payload) -> bytes:
    body = payload if isinstance(payload, str) else json.dumps(payload)
    return f"data: {body}\n\n".encode()


CONTENT = {"choices": [{"delta": {"content": "hi"}}]}
FINISH = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
USAGE = {
    "choices": [],
    "usage": {
        "prompt_tokens": 9,
        "completion_tokens": 4,
        "prompt_tokens_details": {"cached_tokens": 3},
    },
}


def first_content(dialect: str, *events: dict, ndjson: bool = False) -> int | None:
    """The index of the first event that counts as generated content, or None."""
    obs = ResponseObserver(sse=True, dialect=dialect, ndjson=ndjson)
    for i, payload in enumerate(events):
        wire = (json.dumps(payload) + "\n").encode() if ndjson else event(payload)
        obs.feed(wire)
        if obs.first_content_at is not None:
            return i
    return None


def test_first_content_skips_role_and_metadata_events():
    role = {"choices": [{"delta": {"role": "assistant", "content": ""}}]}
    assert first_content("openai", role, role, CONTENT) == 2
    assert first_content("openai", role, FINISH, USAGE) is None
    call = {"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]}
    thinking = {"choices": [{"delta": {"reasoning_content": "hmm"}}]}
    assert first_content("openai", role, call) == 1
    assert first_content("openai", role, thinking) == 1
    assert first_content("openai", {"choices": [{"text": ""}]}, {"choices": [{"text": "x"}]}) == 1

    start = {"type": "message_start", "message": {"usage": {"input_tokens": 3}}}
    block = {"type": "content_block_start", "content_block": {"type": "text", "text": ""}}
    text = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hi"}}
    assert first_content("anthropic", start, block, text) == 2
    tool = {"type": "content_block_start", "content_block": {"type": "tool_use", "id": "t"}}
    assert first_content("anthropic", start, tool) == 1

    created = {"type": "response.created", "response": {"id": "resp_1"}}
    delta = {"type": "response.output_text.delta", "delta": "hi"}
    assert first_content("responses", created, delta) == 1

    empty = {"message": {"role": "assistant", "content": ""}, "done": False}
    full = {"message": {"role": "assistant", "content": "hi"}, "done": False}
    assert first_content("ollama", empty, full, ndjson=True) == 1


def test_json_replies_have_no_first_content_time():
    obs = ResponseObserver(sse=False)
    obs.feed(b'{"choices": [{"message": {"content": "hi"}}]}')
    obs.finish()
    assert obs.first_content_at is None


def test_parse_usage():
    usage = parse_usage(USAGE["usage"])
    assert (usage.prompt_tokens, usage.completion_tokens, usage.cached_tokens) == (9, 4, 3)
    assert parse_usage(None) is None and parse_usage({"x": 1}) is None
    assert parse_usage({"prompt_tokens": 5}).completion_tokens == 0


def test_split_events_handles_both_line_endings_and_partials():
    buf = bytearray(b"data: a\n\ndata: b\r\n\r\ndata: par")
    assert split_events(buf) == [b"data: a\n\n", b"data: b\r\n\r\n"]
    assert bytes(buf) == b"data: par"


def test_passthrough_leaves_bytes_untouched_and_finds_usage():
    obs = ResponseObserver(sse=True)
    stream = [event(CONTENT), event(CONTENT), event(FINISH), event(USAGE), b"data: [DONE]\n\n"]
    out = b"".join(obs.feed(c) for c in stream) + obs.finish()
    assert out == b"".join(stream)
    assert obs.usage.prompt_tokens == 9 and obs.usage.cached_tokens == 3
    assert obs.events == 4 and obs.finish_reason == "stop"  # [DONE] is not counted


def test_strip_mode_drops_only_the_usage_only_event_even_when_chunks_split_events():
    obs = ResponseObserver(sse=True, strip_usage=True)
    whole = b"".join([event(CONTENT), event(FINISH), event(USAGE), b"data: [DONE]\n\n"])
    pieces = [whole[i : i + 7] for i in range(0, len(whole), 7)]  # awkward chunk boundaries
    out = b"".join(obs.feed(p) for p in pieces) + obs.finish()
    assert out == event(CONTENT) + event(FINISH) + b"data: [DONE]\n\n"
    assert obs.usage.completion_tokens == 4
    assert obs.events == 2  # the stripped usage event isn't counted as output


def test_strip_mode_keeps_usage_that_rides_along_with_content():
    combined = {"choices": [{"delta": {"content": "x"}}], "usage": USAGE["usage"]}
    obs = ResponseObserver(sse=True, strip_usage=True)
    assert obs.feed(event(combined)) == event(combined)
    assert obs.usage is not None


def test_strip_mode_flushes_an_unterminated_final_event():
    obs = ResponseObserver(sse=True, strip_usage=True)
    assert obs.feed(b"data: [DONE]") == b""
    assert obs.finish() == b"data: [DONE]"


def test_text_callbacks_get_deltas_tool_calls_and_reasoning():
    seen = []
    obs = ResponseObserver(sse=True, want_text=True, on_text=lambda *a: seen.append(a))
    obs.feed(event({"choices": [{"delta": {"content": "Hel"}}]}))
    obs.feed(event({"choices": [{"delta": {"reasoning_content": "thinking"}}]}))
    obs.feed(event({"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]}))
    obs.feed(event({"choices": [{"text": "legacy"}]}))
    obs.feed(event(FINISH))
    assert seen == [
        ("Hel", None, None),
        (None, None, "thinking"),
        (None, [{"index": 0}], None),
        ("legacy", None, None),
    ]


def test_no_parsing_work_when_nobody_needs_the_content():
    obs = ResponseObserver(sse=True)
    obs.feed(b"data: {not even json}\n\n")  # must not raise or matter
    assert obs.events == 1 and obs.usage is None


def test_json_responses_report_usage_and_text():
    seen = []
    obs = ResponseObserver(sse=False, want_text=True, on_text=lambda *a: seen.append(a))
    body = {
        "choices": [{"message": {"content": "hello there"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 2},
    }
    raw = json.dumps(body).encode()
    assert obs.feed(raw[:10]) == raw[:10] and obs.feed(raw[10:]) == raw[10:]
    obs.finish()
    assert obs.usage.prompt_tokens == 7 and obs.json_text_chars == 11
    assert seen == [("hello there", None, None)] and obs.finish_reason == "stop"


def test_embedding_replies_are_captured_as_a_vector_summary():
    seen = []
    obs = ResponseObserver(sse=False, want_text=True, on_text=lambda *a: seen.append(a))
    body = {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
        "usage": {"prompt_tokens": 5, "total_tokens": 5},
    }
    obs.feed(json.dumps(body).encode())
    obs.finish()
    assert obs.usage.prompt_tokens == 5 and obs.usage.completion_tokens == 0
    assert len(seen) == 1 and seen[0][1] is None
    assert json.loads(seen[0][0])["data"][0]["embedding"] == "[vector: 2 dims]"


def test_huge_json_responses_are_not_buffered_but_usage_is_still_found_at_the_end():
    obs = ResponseObserver(sse=False)
    head = b'{"data": [' + b"0.1," * (MAX_JSON_BODY // 4 + 10)
    tail = b'0.2], "usage": {"prompt_tokens": 42, "completion_tokens": 0}}'
    obs.feed(head)
    obs.feed(tail)
    assert len(obs._json) == 0  # nothing retained
    obs.finish()
    assert obs.usage.prompt_tokens == 42
