# Upstreams

```yaml
- name: gpu-box
  type: ollama | openai | anthropic   # the protocol AttoRouter speaks to this upstream, see Protocol translation
  base_url: ...
  api_key: ...                  # optional
  max_concurrent: 1             # required, >= 1
  headers: { X-Foo: bar }       # optional extra headers
  timeout:
    connect: 5s
    first_byte: 120s            # model load time on a cold GPU can be long
    total: 10m
    idle: 60s                   # max gap between streamed chunks
  health:
    interval: 10s               # active probe interval
    probe: auto                 # auto | models | none (auto = GET /v1/models or /api/tags)
    failure_threshold: 3        # consecutive failures -> unhealthy
    recovery_threshold: 2       # consecutive successes -> healthy
  context: 8192                 # optional default context window (tokens) for its members; members can override,
                                # or `auto` (type: openai, llama.cpp / Unsloth) to read it from GET /props
  context_poll: 15s             # only with context: auto: how often to re-read the window (picks up restarts)
  models: [...]                 # optional allow-list of what this upstream may serve
  stream_usage: true            # ask the server for token usage in streams (stream_options.include_usage)
  slot_pinning: false           # type: openai (llama.cpp) only: send id_slot so a session keeps its KV-cache slot
  loaded_poll: 5s               # type: ollama only: how often to ask /api/ps what is loaded (0 = never)
  paused: false                 # maintenance switch: true = no new work, see Health, pausing and draining
  cache_style: auto             # auto | anthropic | openai | none, see Prompt caching
```

Notes:

- **`max_concurrent`** is the heart of the design. Typical values: `1` for a single-GPU Ollama/llama.cpp box that slows down under concurrency, the server's `--parallel`/`OLLAMA_NUM_PARALLEL` value if you've enabled batching, or a high number for cloud APIs.
- **Slots count requests, not tokens.** A slot is held until the response is finished (streams included) or the client disconnects.
- **Client disconnects cancel the upstream request** and free the slot immediately, so abandoned chats don't hog a GPU.
- **Cold-start tolerance.** `first_byte` should be generous. Local servers may need to load a model before they emit anything.
- **Anthropic.** `type: anthropic` speaks the native Messages API, with full translation to and from OpenAI chat; see [Protocol translation](./client-api.md#protocol-translation-and-the-anthropic-adapter).
- **Ollama.** Uses Ollama's OpenAI-compatible endpoint for inference, and its native endpoints (`/api/tags`, `/api/ps`) for health and loaded-model tracking.

---
