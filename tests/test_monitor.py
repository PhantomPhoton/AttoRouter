import time

from attorouter.core.monitor import (
    QUEUE_SIZE,
    Monitor,
    Subscriber,
    Trace,
    redact_images,
    summarize_embedding_reply,
)


def test_inline_images_are_replaced_but_text_and_remote_urls_are_not():
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + "A" * 4096},
                    },
                    {"type": "image_url", "image_url": {"url": "https://example.test/cat.png"}},
                ],
            }
        ]
    }
    out = redact_images(body)
    parts = out["messages"][0]["content"]
    assert parts[0]["text"] == "what is this"
    assert parts[1]["image_url"]["url"] == "[image: image/png, 3 KB]"
    assert parts[2]["image_url"]["url"] == "https://example.test/cat.png"
    assert body["messages"][0]["content"][1]["image_url"]["url"].startswith(
        "data:"
    )  # original intact


def test_embedding_vectors_are_replaced_with_a_size_placeholder():
    openai = {
        "object": "list",
        "data": [
            {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]},
            {"object": "embedding", "index": 1, "embedding": [0.4]},
        ],
        "usage": {"prompt_tokens": 5, "total_tokens": 5},
    }
    out = summarize_embedding_reply(openai)
    assert out["data"][0]["embedding"] == "[vector: 3 dims]"
    assert out["data"][1]["embedding"] == "[vector: 1 dims]"
    assert out["usage"] == openai["usage"]
    assert openai["data"][0]["embedding"] == [0.1, 0.2, 0.3]  # original intact

    ollama = summarize_embedding_reply({"embeddings": [[1.0, 2.0], [3.0]]})
    assert ollama == {"embeddings": ["[vector: 2 dims]", "[vector: 1 dims]"]}
    legacy = summarize_embedding_reply({"embedding": [1.0, 2.0, 3.0, 4.0]})
    assert legacy == {"embedding": "[vector: 4 dims]"}
    assert summarize_embedding_reply({"choices": [{"message": {"content": "hi"}}]}) is None


async def test_a_slow_subscriber_drops_events_instead_of_growing_or_blocking():
    sub = Subscriber()
    for i in range(QUEUE_SIZE):
        sub.push({"type": "request.update", "i": i})
    assert sub.queue.full() and not sub.resync
    sub.push({"type": "request.update", "i": -1})
    assert sub.resync  # metadata lost: the sender will start over from a snapshot
    sub.push({"type": "request.delta", "id": "x", "text": "t"})
    assert sub.missed == 1 and sub.queue.qsize() == QUEUE_SIZE


def test_body_tap_only_exists_when_capture_is_on_and_someone_is_watching():
    monitor = Monitor(lambda: [])
    trace = Trace(id="r1", key="k", model="m", router="r", priority=1)
    assert monitor.tap_for(trace, capture=True) is None  # nobody connected
    watcher = monitor.subscribe()
    assert monitor.tap_for(trace, capture=False) is None  # key doesn't capture
    tap = monitor.tap_for(trace, capture=True)
    assert tap is not None and trace.has_body
    tap.delta("hello")
    assert watcher.queue.get_nowait()["text"] == "hello"


async def test_traces_move_from_active_to_a_bounded_recent_list():
    monitor = Monitor(lambda: [{"name": "u"}])
    sub = monitor.subscribe()
    trace = monitor.begin(Trace(id="r1", key="k", model="m", router="r", priority=1))
    assert "r1" in monitor.active
    monitor.update(trace, "routed", "routed")
    monitor.finish(trace, "completed", "done", completion_tokens=3)
    monitor.update(trace, "streaming", "ignored after finish")  # finished traces are frozen
    assert "r1" not in monitor.active and monitor.recent[-1].state == "completed"
    statuses = []
    while not sub.queue.empty():
        statuses.append(sub.queue.get_nowait()["state"])
    assert statuses == ["received", "routed", "completed"]
    snapshot = monitor.snapshot()
    assert snapshot["upstreams"] == [{"name": "u"}] and snapshot["requests"][0]["id"] == "r1"


def test_in_flight_streams_report_a_live_tokens_per_s():
    trace = Trace(
        id="r1",
        key="k",
        model="m",
        router="r",
        priority=1,
        stream=True,
        generating_since=time.time() - 2.0,
        completion_tokens=10,
        estimated=True,
    )
    rate = trace.to_dict()["tokens_per_s"]
    assert rate is not None and 4.0 <= rate <= 6.0
    trace.duration_ms = 2500
    trace.ttft_ms = 500
    trace.generating_since = None
    trace.done = True
    assert trace.to_dict()["tokens_per_s"] == 5.0  # 10 tokens / 2s generating
