# Architecture

- **Python 3.12+**, fully `async`, managed with **uv** (`pyproject.toml`, `uv.lock`).
- **FastAPI + uvicorn**: ASGI apps, native WebSocket and SSE streaming.
- **httpx** (`AsyncClient`) for upstream calls with streaming and per-upstream connection pools.
- **pydantic v2** for the config schema and request/event models.
- **ruamel.yaml** for comment-preserving config round-trips.
- **watchfiles** for config change detection.
- **tokenizers** (optional extra) for exact token counting, loading local `tokenizer.json` files only.
- Dev: **pytest + pytest-asyncio**, **respx** and fake upstream servers, **ruff** (lint and format). Everything is Python run through `uv`; there is no Node or other toolchain.

**One process, one event loop, one worker, two listeners** (service and admin, each its own socket, sharing the same in-memory core). All scheduler state is in memory and mutated only from the event loop, so there are no locks and no cross-process coordination. At home-lab scale (tens of concurrent requests) this is far more than enough; the proxy work is I/O-bound streaming. Run a second instance only as cold standby.

```
src/attorouter/
  cli.py  runner.py      # entry point; starts both listeners on one loop
  service.py             # service-listener app (client API, /healthz)
  security.py            # key hashing and constant-time comparison
  config/                # schema (pydantic), loader, checks, writer (ruamel)
  core/                  # runtime, scheduler, health, affinity, context fit, slots,
                         # rate limits, response pins, loaded-model tracking,
                         # usage, stats, metrics, monitor (event bus)
  proxy/                 # client endpoints, auth, forwarding and streaming,
                         # Anthropic/Ollama translation, prompt-cache transforms, uploads
  admin/                 # admin app, host/origin guard, UI (HTML, JS, CSS)
tests/
```

Design notes:

- **Config is an immutable snapshot**; runtime state (slots, health, pins) is keyed by upstream name and carried across reloads, so a reload never "forgets" an in-flight request. Pause is not runtime state; it is read from the new snapshot.
- **Every request state transition emits an event**; the websocket, metrics and statistics are all subscribers.
- **Slot accounting uses a context manager** guaranteeing release on completion, error, or client disconnect (task cancellation).
- **Adapters** isolate provider quirks (health probes, model listing, name handling), leaving the proxy path as thin passthrough.

---
