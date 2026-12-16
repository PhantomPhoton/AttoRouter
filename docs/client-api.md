# Client API

AttoRouter speaks several client-facing protocols. Every protocol goes through the same pipeline (auth, queue, router, slot), so priority, affinity, pausing and the live monitor behave identically regardless of which API a client uses.

| Endpoint                                                                                                 | Purpose                                                                                                             |
| -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `POST /v1/chat/completions`                                                                              | OpenAI chat: streaming (SSE) and non-streaming, tools, vision                                                       |
| `POST /v1/completions`                                                                                   | Legacy OpenAI completions                                                                                           |
| `POST /v1/embeddings`                                                                                    | Embeddings                                                                                                          |
| `GET /v1/models`, `GET /v1/models/{id}`                                                                  | Model groups visible to the calling key. Returns Anthropic-shaped data when the request carries `anthropic-version` |
| `POST /v1/messages`                                                                                      | **Anthropic Messages**, so Claude-native clients (Claude Code, the Anthropic SDKs) work via `ANTHROPIC_BASE_URL`    |
| `POST /v1/messages/count_tokens`                                                                         | Anthropic token counting (a local estimate; no upstream call, no slot)                                              |
| `POST /api/chat`, `/api/generate`, `/api/embed`, `GET /api/tags`, `/api/show`, `/api/ps`, `/api/version` | **Ollama-native**, for tools that only speak Ollama (Home Assistant's Ollama integration, many editors)             |
| `POST /v1/audio/transcriptions`, `POST /v1/audio/speech`                                                 | Speech-to-text and text-to-speech (Whisper/Piper/Kokoro-style servers; Home Assistant voice pipelines)              |
| `POST /v1/rerank`                                                                                        | Reranking for RAG stacks (Jina/Cohere-style, served by vLLM, llama.cpp, TEI)                                        |
| `POST /v1/images/generations`                                                                            | Image generation (JSON passthrough to OpenAI-style image servers)                                                   |
| `POST /v1/responses`, `GET`/`DELETE /v1/responses/{id}`, `POST .../cancel`, `GET .../input_items`        | OpenAI Responses API, passthrough with hard response-id pinning                                                     |

Not provided: files, fine-tuning, assistants, vector stores, batches, realtime and the Conversations API. They are stateful provider features; the priority queue already covers the "run this later" case.

**Passthrough first.** Request bodies are forwarded as-is except for the `model` rewrite and any [prompt caching](./prompt-caching.md) transform. Unknown fields pass through so new provider features keep working. Response headers include `X-AttoRouter-Request-Id` and `X-AttoRouter-Upstream`.

**Errors** are rendered in the client's protocol (OpenAI-shaped `{"error": {...}}`, Anthropic-shaped `{"type": "error", ...}`, or Ollama's `{"error": "..."}`) with `401/403` auth, `404` unknown model, `429` queue full or rate limited, `503` queue timeout or no upstreams.

### Capability kinds

Audio, rerank and embedding backends are routed with the same machinery as chat, and slots matter even more for them (STT and an LLM often share one GPU). A model group may declare what it serves with `kind`; if omitted, the group is unrestricted and any endpoint may use it. When set, an endpoint only resolves groups whose kind matches:

```yaml
models:
  - { name: whisper,   kind: transcription,      router: stt,  members: [ "gpu-box/whisper-large-v3" ] }
  - { name: nomic,     kind: embedding,          router: local_pool_then_cloud, members: [ ... ] }
  - { name: llama-8b,  kind: [chat, embedding],  router: local_then_cloud,      members: [ ... ] }
```

`kind` is one of `chat`, `embedding`, `rerank`, `transcription`, `speech`, `image`, or a list of them. Setting it is recommended for non-chat models.

### Ollama-native API

`/api/chat`, `/api/generate`, `/api/embed` and `/api/embeddings` work against any upstream: an `ollama` upstream gets them as-is (only `model` rewritten), an `openai` or `anthropic` upstream gets them translated (including NDJSON streaming, tool calls, images, `format` as a JSON schema, and the sampling `options` that exist in OpenAI). Like the Anthropic adapter it is strict: an option or field with no equivalent (`mirostat`, `raw`, `template`, ...) is a `400` unless `adapters.strict: false`; server-tuning options (`num_ctx`, `num_gpu`, `keep_alive`, ...) are ignored silently since they change no output. `model:latest` resolves to the group `model`. `/api/tags` lists the groups whose `kind` is unset, `chat` or `embedding`; `/api/show` reports their capabilities and context window (`attorouter.context_length`, and `num_ctx` in `parameters`); `/api/ps` is always empty (what is loaded is the upstreams' business); `/api/version` reports a fixed Ollama-compatible version.

### Audio, rerank and images

`POST /v1/rerank` and `POST /v1/audio/speech` are JSON passthroughs (rerank usage is read from `usage.total_tokens`; the speech reply is streamed back byte for byte). `POST /v1/audio/transcriptions` is read only as far as its `model` field, then the rest of the upload is streamed to the upstream as it arrives, with `model` rewritten to the member's name and nothing written to disk. Clients send `model` before the file, so this holds no more than a few hundred bytes; if a client sends the file first, only that much is held until `model` appears. A transcription whose body has already begun streaming cannot be retried on another upstream. `POST /v1/images/generations` is the same kind of JSON passthrough; image models are slow, so give that upstream a generous `timeout.first_byte`, and note that a reply carrying `b64_json` images is relayed as it arrives, never stored (the monitor shows token counts only when the server reports `usage`). These endpoints need an `openai`-type upstream; an `anthropic` upstream answers `400 unsupported_endpoint`.

### Responses API and hard pinning

`POST /v1/responses` is a passthrough to `openai`-type (and Ollama) upstreams that implement it; `anthropic` upstreams answer `400 unsupported_endpoint`. Unlike chat, it is **stateful**: `previous_response_id` only means something to the server that created the response. So AttoRouter records `response id -> upstream` as each response goes by (the id is read from the JSON reply, or from the first stream event) and treats it as a **hard** pin, not session affinity's soft tiebreak:

- A follow-up with `previous_response_id` can only run on that upstream. Every other member is excluded, there is no retry elsewhere, and if the pinned upstream is down or paused the request waits for it like any queued request (until the client leaves, or until `queue.max_wait` if set). It never silently lands on a box that does not have the history.
- `GET /v1/responses/{id}`, `DELETE`, `POST .../cancel` and `GET .../input_items` are forwarded to the pinned upstream. These are bookkeeping calls, so they take no slot and no queue position; `DELETE` also forgets the pin.
- **Keys are isolated.** The upstream has one credential for everyone, so AttoRouter remembers which key created each response; another key naming that id gets the same `404` as an unknown one, for follow-ups and for the verbs above.
- A follow-up must use a model group that contains the pinned upstream (`400 previous_response_wrong_model` otherwise). If the upstream has since been removed from the config, the id is `404`.
- Responses created with `store: false` are not pinned, and the `conversation` parameter is refused with `400`; use `previous_response_id`.
- Token usage (including cached tokens) and reply text for the live monitor are read from the Responses events.

```yaml
response_pins:
  ttl: 30d                  # how long an id stays pinned (OpenAI itself keeps responses 30 days)
  max_entries: 100000       # oldest pins are dropped first
  file: response_pins.json  # relative to server.state_dir; without state_dir the pins are memory-only
  unknown_id: reject        # reject = 404 for an id we have no pin for; route = pass it to normal routing
```

The pin table holds only ids, upstream and model-group names and key names, never prompts or replies, and is saved to `<state_dir>/response_pins.json` every few seconds so pins survive a restart. Ids created before AttoRouter (or before its pin file) are unknown: `reject` tells the client so; `route` lets the upstream answer for itself.

### Protocol translation and the Anthropic adapter

An upstream's `type` decides which protocol AttoRouter speaks *to it*: `openai`, `ollama`, or `anthropic`. A client's endpoint decides the protocol it speaks *to AttoRouter*. When the two match, the request is **passthrough**. When they differ, the adapter translates through an internal canonical form (OpenAI chat-completions shaped).

| Client endpoint        | `openai` upstream | `ollama` upstream                          | `anthropic` upstream |
| ---------------------- | ----------------- | ------------------------------------------ | -------------------- |
| `/v1/chat/completions` | passthrough       | passthrough (via Ollama's OpenAI endpoint) | **translate**        |
| `/v1/messages`         | translate         | translate                                  | **passthrough**      |
| `/api/chat` (Ollama)   | translate         | passthrough (native)                       | translate            |

This means a model group can mix providers freely: an Anthropic-speaking client can be served by a local Llama, and an OpenAI-speaking client by Claude.

**Anthropic upstream** (`type: anthropic`):

```yaml
- name: claude
  type: anthropic
  base_url: https://api.anthropic.com      # default
  api_key: ${ANTHROPIC_API_KEY}            # sent as x-api-key
  anthropic_version: "2023-06-01"          # sent as anthropic-version
  anthropic_beta: []                       # optional anthropic-beta header values
  default_max_tokens: 4096                 # Anthropic requires max_tokens; used when the client omits it
  max_concurrent: 4
```

Health probes use `GET /v1/models`. `529 overloaded` and `429` are treated as retryable and counted as passive health failures.

Translation (OpenAI chat to/from Anthropic Messages):

- **System prompt:** `system`/`developer` messages become the top-level `system` blocks.
- **Content:** text and images (`data:` URIs become base64 sources, `http(s)` URLs become URL sources).
- **Tools:** `tools` / `tool_choice` map to Anthropic tools; assistant `tool_calls` become `tool_use` blocks; `tool` role messages become `tool_result` blocks in a user turn. Consecutive same-role turns are merged to satisfy alternation.
- **Parameters:** `stop` becomes `stop_sequences`; `max_tokens`/`max_completion_tokens` map (defaulted per above); `temperature` is clamped to Anthropic's range; `n > 1` is rejected.
- **Streaming:** Anthropic's event stream (`message_start`, `content_block_*`, `message_delta`, `message_stop`) is converted to OpenAI chunks, including tool-call argument deltas and the final usage chunk (when `stream_options.include_usage` is set).
- **Finish reasons:** `end_turn` to `stop`, `max_tokens` to `length`, `tool_use` to `tool_calls`, `stop_sequence` to `stop`.
- **Usage:** `input_tokens`/`output_tokens` map to prompt/completion tokens; cache read/creation tokens are surfaced for the monitor and mapped to `prompt_tokens_details.cached_tokens`.
- **Prompt caching:** `auto_cache_control` is applied to the native Anthropic body after translation, so it works for OpenAI-speaking clients too.

Passthrough (`/v1/messages` to an Anthropic upstream) changes nothing but `model` and optional cache markers, so extended thinking, citations, PDFs and server tools all keep working.

**Lossy translation is explicit, not silent.** Features with no equivalent on the other side (for example Anthropic `thinking` blocks or citations going to a local model, or OpenAI `logprobs` going to Claude) are either mapped on a best-effort basis where it's well defined, or rejected with a clear `400 unsupported_feature` error. Rejection is the default (`adapters.strict: true`); `adapters.strict: false` drops unsupported fields instead of failing.

---
