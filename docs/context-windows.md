# Context windows

Home setups often mix machines with very different context windows (a 70B at 16k on one box, a 32B at 64k on another, a cloud model at 128k+). Sending a long conversation to the small one either fails or, worse, **gets silently truncated** (Ollama does this when a prompt exceeds `num_ctx`). Declaring `context` lets the router steer around it.

```yaml
upstreams:
  - { name: gpu-box,    ..., context: 16384 }        # default for everything on this upstream

models:
  - name: llama-70b
    members:
      - { upstream: gpu-box, model: "llama3.1:70b" }                    # inherits 16384
      - { upstream: cloud,   model: "gpt-4o-mini", context: 128000 }    # member override
```

- **Declare what is actually loaded, not the model's maximum.** The right number is the runtime setting: Ollama's `num_ctx`, llama.cpp's `-c`/`--ctx-size`, vLLM's `--max-model-len`. Note that llama.cpp divides `--ctx-size` across `--parallel` slots, so a 32768 context with 4 slots is 8192 per request.
- **`context: auto` (llama.cpp / Unsloth).** On a `type: openai` upstream that is llama.cpp (Unsloth Studio runs it underneath), `context: auto` reads the window from `GET /props` (`default_generation_settings.n_ctx`, already divided across `--parallel` slots). It is re-read every `context_poll` (default `15s`) and right after the upstream recovers from being unhealthy, so a restart with a different `--ctx-size` is picked up without touching the config. A `context` written on a member always wins over the discovered value; until a window has been read (or if the endpoint doesn't exist) the member is not filtered; a failed poll keeps the last known value. A window belongs to a model, so the monitor card lists **every loaded model with max input and its current runtime context window**: from `GET /v1/models` on servers that mark loaded models and report `context_length` / `max_context_length` / `max_input_tokens` (Unsloth Studio, llama.cpp's router mode), otherwise the one model `/props` names with the window it reported. The card shows the runtime `context_length`, not the model's larger absolute `max_context_length`. When the server omits `max_input_tokens`, the card shows the calculated value (`total − default_output`). Ollama upstreams list what `/api/ps` reports the same way. Placement uses that model's max input (or the calculated room) rather than double-counting output against the full window.
- **What a request "needs":** the prompt's token count times a safety margin (`1 + margin`). That is compared to the member's **input room**: the server's `max_input_tokens` when reported, otherwise the full window minus the output budget (`max_tokens` / `max_completion_tokens` if given, otherwise `default_output`). How the prompt is counted depends on the member's `tokenizer`, below.
- **Tokenizers.** Counting is set per upstream or per member (member wins):

  ```yaml
  upstreams:
    - { name: gpu-box, ..., tokenizer: "hf:/etc/attorouter/tokenizers/llama3.json" }
    - { name: cloud,   ..., tokenizer: estimate }       # no tokenizer file? the conservative estimate is fine
  ```

| `tokenizer`          | How                                                                                                                            | Needs                                                                  |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------- |
| `estimate` (default) | Deliberately conservative heuristic (roughly characters / 3, plus a fixed allowance per image)                                 | Nothing                                                                |
| `hf:<path>`          | Hugging Face `tokenizers` loaded from a local `tokenizer.json`; exact for most local models (Llama, Qwen, Mistral, Gemma, ...) | `attorouter[tokenizers]` and the model's `tokenizer.json` file on disk |

  - **Fully offline.** Tokenizers are only ever loaded from local files; AttoRouter never downloads a tokenizer or vocabulary. The `hf:` option takes a file path, nothing else. For models you have no file for, such as hosted ones, use `estimate`.
  - The tokenizer library is an **optional extra** so the base install stays small. If a configured tokenizer can't be loaded, `attorouter check` fails with a clear message, and at runtime the member falls back to `estimate` with a warning instead of breaking requests.
  - A count covers message text, replayed reasoning (`reasoning_content`, `reasoning`, `thinking`, `reasoning_details`, and Responses reasoning items), tool calls and their results, tool definitions, and a fixed per-message chat-template overhead, because the server's template adds tokens that plain text tokenization doesn't see. The margin still applies on top. History a Responses follow-up refers to only through `previous_response_id` is stored on the server and is not in the request, so it cannot be counted.
  - A group whose members use different tokenizers counts the prompt once per distinct tokenizer, lazily and at most once per request. Counting runs in a worker thread so a very large prompt can't stall the event loop.
- **Where it fits in routing:** a member that doesn't fit is simply not eligible, so the tier falls through to the next tier exactly as it would for an unhealthy member. A short chat goes to the preferred box, and the same conversation, once it grows past that box's window, moves on to a bigger one.
- **Fail fast when nothing could ever fit.** If *no configured member* of the group fits (even ignoring health and pause), the request is rejected immediately with `400 context_length_exceeded` and the numbers involved, instead of queueing. If a fitting member exists but is currently down, paused or busy, the request queues for it as usual.
- **Affinity:** a pinned member that no longer fits is ignored, and the session re-pins to the one that serves it.
- **Visible in the monitor:** skipped members are reported on the request, e.g. `skipped gpu-box (input 15360 < ~21k needed)`.
- **Tuning, per router** (rarely needed):

  ```yaml
  context_check:
    enabled: true          # default; members with no declared context are never filtered
    margin: 10%            # safety margin on the prompt estimate
    default_output: 1024   # output budget when the request sets no max_tokens
  ```

- **Not truncation.** AttoRouter never trims or summarises a prompt to make it fit; it only chooses where to send it, or says no.

