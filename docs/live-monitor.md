# Live request monitor

A page in the admin UI, fed by a **WebSocket**, showing traffic as it happens. Upstream cards show state, slots in use, queue depth and loaded models; the request table shows each request's progress.

### Request lifecycle

```
received ─▶ queued ─▶ routed ─▶ streaming ─▶ completed
   │           │         │          │└──────▶ failed
   │           │         │          └───────▶ cancelled (client went away)
   │           │         └─▶ (retry) ─▶ queued
   │           └────────────────────────────▶ failed (queue timeout / rejected)
```

Each row shows: time, key name, model group, **status text**, upstream/model once routed, queue position and wait time, time-to-first-token, tokens in/out and tokens/sec when available, duration. Queue wait, TTFT, duration and tok/s tick live while a request is in flight; streaming tok/s uses a running out-token estimate (one per stream event) until the upstream's final usage arrives.

Example status texts: `waiting for router "local_then_cloud" (position 3)`, `waiting for an available upstream`, `routed`, `routed (session affinity, slot 1)`, `streaming`, `completed`, `retrying on another upstream after a failure (HTTP 503)`, `failed: upstream timeout`. The upstream and model are in their own columns, so the status doesn't repeat them.

### WebSocket protocol

`GET /admin/ws` (admin listener only). On connect the server sends a snapshot, then deltas:

```jsonc
{ "type": "snapshot",
  "upstreams": [ { "name": "gpu-box", "state": "healthy", "in_flight": 1, "max_concurrent": 1, "queued_for": 3 } ],
  "requests":  [ /* active + recent N */ ] }

{ "type": "request.update",
  "id": "req_01J...", "ts": 1765690000.12,
  "state": "routed", "status": "routed (slot 1)",
  "key": "kitchen-assistant", "model": "llama-70b", "router": "local_then_cloud",
  "upstream": "gpu-box", "upstream_model": "llama3.1:70b", "upstream_type": "openai",
  "endpoint": "messages", "api": "anthropic",   // how the client called us, and whose API that is: differs from upstream_type = translated
  "needs": ["tools"], "stream": true,           // capabilities the request needs; whether it streams
  "priority": 100, "queue_pos": null, "queued_since": 1765690000.01,  // wall clock when it entered the queue; cleared once queued_ms is set
  "sent_since": null,  // wall clock when sent upstream; live TTFT until the first token, then cleared
  "generating_since": null,  // wall clock of the first generated token; live tok/s until the request finishes
  "affinity": true, "cached_tokens": null,
  "has_body": false }   // true when the key has capture_bodies enabled; the text itself travels in separate request.body / request.delta events

{ "type": "upstream.update", "name": "gpu-box", "state": "draining", "in_flight": 1 }
{ "type": "config.reloaded", "ok": true, "error": null }
```

### History and privacy

- A bounded in-memory ring buffer (the last 200 requests) backs the live view; it is gone after a restart. Long-term usage totals are kept separately as [usage statistics](./usage.md).
- **Prompt and response text is never written to disk** (not to a database, not to log files, not to temp files). Requests from other keys reach the UI as metadata only. Streaming text is opt-in **per access key** with `capture_bodies: true`, and travels only over the admin WebSocket.
- `GET /metrics` exposes Prometheus counters/gauges/histograms (queue depth, in-flight per upstream, request/TTFT/queue-wait histograms, tokens including cached prompt tokens, rate-limit refusals) on the admin listener when `admin.metrics: true` (off by default).
  - Failures: `attorouter_upstream_failures_total{upstream,model,reason}` counts every failed attempt against an upstream, including ones that were retried elsewhere, with `reason` one of `timeout`, `unreachable`, `removed`, `http_4xx`, `http_5xx`, `http_429` (Anthropic overload), `stream_stalled` or `stream_failed`. `attorouter_requests_total{outcome="failed"}` counts requests that ended in failure, and `attorouter_upstream_probes_total{upstream,result}` counts active health probes.
  - Usage: `attorouter_requests_total{key,model,router,upstream,outcome}` and `attorouter_tokens_total{key,model,router,upstream,type}` (`type` is `prompt`, `completion` or `cached`) answer "who used what" without the built-in usage statistics; `attorouter_estimated_requests_total{key,model,router,upstream}` counts requests whose tokens were estimated because the upstream reported none. Label values are config names, so cardinality stays bounded by the config; the latency histograms stay per model and upstream.
  - `attorouter_time_to_first_token_seconds` (and the monitor's TTFT) runs from sending the request to the upstream until the first generated content of a stream: text, reasoning or a tool call. Role-only and metadata events don't count, queue wait is excluded (it has its own histogram), and replies that aren't streamed have no TTFT.
  - **Series start at zero.** Every counter and histogram series the config can produce is reported at 0 from startup (and after a reload adds keys, models or upstreams), so none is missing until its first event and `rate()` / `increase()` see the first occurrence. That is one series per key, model, upstream and outcome you could ever see: rate limits only for the limits a key actually has, and only the models a key may use.
  - Also: `attorouter_rate_limited_total`, `attorouter_request_duration_seconds`, `attorouter_time_to_first_token_seconds`, `attorouter_queue_wait_seconds`, and gauges for queue depth, per-upstream in-flight / slots / up / paused, session pins and config reload status.

### Viewing prompts and responses per key

Set `capture_bodies: true` on an [access key](./access-keys.md) and the prompts and responses of requests made with that key are **streamed to connected admin WebSocket clients**. Other keys are unaffected, so you can watch one client without exposing the rest of the household.

The text has exactly one path: from the request pipeline straight out over the WebSocket. There is no HTTP endpoint that returns it, no history, and no server-side buffer. It is **live only**: if nobody is watching, the text is not kept at all. There are no settings beyond the per-key `capture_bodies` flag, and no size limit: text is passed through in full, because nothing is stored.

WebSocket messages (on the admin listener's `GET /admin/ws`). There is nothing to subscribe to: every connected client receives them, for requests made with a capture-enabled key.

```jsonc
// server -> client
{ "type": "request.body",  "id": "req_01J...", "request": { /* messages, params, tools */ }, "as_sent": null }
{ "type": "request.delta", "id": "req_01J...", "text": "Hello", "tool_calls": null }
{ "type": "request.end",   "id": "req_01J...", "finish_reason": "stop", "error": null }
```

- **Request:** the client's request as received (`messages`/`system`, parameters, tool definitions), *before* model rewriting or prompt caching transforms. Optionally also the forwarded form after translation/transforms (`as_sent`), the useful view when debugging adapter or `cache_control` behaviour.
- **Response:** for streams, text and tool-call deltas are forwarded as they arrive, so you can watch a response being written. Errors are sent as well. The UI reassembles the deltas into a readable response.
- **Not sent:** `Authorization`/`x-api-key` headers, upstream credentials, and audio payloads (metadata only). Inline base64 images are replaced with a placeholder like `[image: image/png, 412 KB]`. Embedding replies keep `data[]` (and Ollama's `embeddings` / `embedding`) but each vector is replaced with `[vector: N dims]`.
- **Live only.** Nothing is retained. (While a non-streaming reply is in flight, the proxy holds at most the first 2 MiB of it in memory to read its `usage` block, and drops it when the request ends.) A request that started *before* you connected shows metadata only; everything from the next request on is complete. The browser tab keeps up to 50 requests in page memory, expiring the oldest and its captured text first; refreshing the page or closing the tab loses it.
- **Slow browsers can't hurt requests.** Each WebSocket connection has a small bounded send queue. If a browser can't keep up, text for that connection is dropped (and the UI shows a "missed some text" marker) rather than building up in server memory or slowing the request being proxied.
- **Nobody connected means nothing is captured.** With no admin WebSocket connected, the server doesn't even copy the text, and nothing is logged.
- **Admin only.** Bodies are never put in the regular broadcast events (those carry only `has_body: true`). A client key can't read anything back.
- **Visible.** Keys with capture enabled show an indicator in the Keys tab and in the monitor rows. It is opt-in, so there is no warning on save; `attorouter check` only warns when the admin listener is disabled and capture therefore does nothing.
- **Controls:** capture is configured only in `keys.yaml` (or the UI, if it may edit that file), and can be switched on for a key and hot-reloaded without a restart. Turning it off stops the stream immediately.

---
