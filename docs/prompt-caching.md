# Prompt caching

Many upstreams can reuse the already-processed prefix of a prompt, so long system prompts and long conversations are cheaper and faster on later turns. Some do it automatically, some need a hint in the request. The **prompt caching** router option adds the right hint for you, so clients don't need to know which provider is on the other end.

This is about *upstream* prompt caching. AttoRouter does not cache responses itself.

Configured per router:

```yaml
prompt_cache:
  enabled: true

  anthropic:                       # Claude via Anthropic, Bedrock, Vertex AI, Azure AI
    auto_cache_control: true       # add cache_control breakpoints to system prompt + trailing turn
    ttl: 5m                        # 5m (provider default) | 1h (long sessions; costs more to write)

  openai:                          # OpenAI and Azure OpenAI
    system_first: true             # hoist system/developer messages to the front
    cache_key: session             # none | session | router: set prompt_cache_key if the client didn't
    retention: default             # default | 24h  (prompt_cache_retention, where the model supports it)
```

A router can serve members of different families (for example `gpu-box` as a local Llama and `cloud` as Claude), so these options are applied **per attempt, after a member has been chosen**, using that member's upstream. The original client body is never modified in place, so a retry on a different upstream starts from the pristine request. Upstreams with no caching family (Ollama, llama.cpp, vLLM, LM Studio) get the request untouched.

### Which upstreams get which treatment

Each upstream has a `cache_style`:

```yaml
upstreams:
  - name: claude-via-gateway
    type: openai
    base_url: https://openrouter.ai/api/v1
    cache_style: anthropic        # auto | anthropic | openai | none   (default: auto)
```

`auto` guesses from the upstream's type, `base_url` host and the member's model name (e.g. `api.anthropic.com` or any `claude*` model on Bedrock/Vertex/Azure AI becomes `anthropic`; `api.openai.com` or Azure OpenAI becomes `openai`; anything else becomes `none`). Set it explicitly for gateways in front of a provider, where it can't be guessed. `none` always means "don't touch the request".

### Anthropic style (`auto_cache_control`)

> Direct `api.anthropic.com` uses `type: anthropic` (Anthropic's own OpenAI-compatibility endpoint ignores `cache_control`, so don't point a `type: openai` upstream at it). The markers are applied to the native body after any [translation](./client-api.md#protocol-translation-and-the-anthropic-adapter), so OpenAI-speaking clients benefit too. OpenAI-compatible gateways in front of Claude accept the markers on the OpenAI-format body, so `type: openai` + `cache_style: anthropic` works for them.

- Adds a `cache_control: {"type": "ephemeral"}` breakpoint, with `"ttl": "1h"` if configured, to the **last content block of the system prompt** and the **last content block of the final turn**. String message content is converted to a content-block list where needed.
- The system prompt is the stable prefix that every turn shares; the trailing breakpoint extends the cached prefix by one turn each time, so a conversation reads almost entirely from cache.
- **Client wins.** If the request already contains any `cache_control`, it's left alone (providers cap the number of breakpoints, and the client presumably knows what it wants).
- **`ttl`**: empty or `5m` uses the provider default. `1h` suits long-running sessions with gaps between turns, but costs more to write to the cache, so it is not the default.
- Prompts shorter than the provider's minimum cacheable size are simply not cached; the marker is harmless.
- The provider's cache is shared by everyone using the **same upstream credentials**. AttoRouter does not isolate cache hits between access keys. Fine for a household, worth knowing if you share a gateway with people who shouldn't see each other's prompt-timing behaviour.

### OpenAI style

OpenAI caches automatically on an exact **prefix** match; there's nothing to switch on, only ways to avoid breaking it.

- **`system_first`**: moves `system` and `developer` messages to the front of `messages`, keeping their relative order. A system message that arrives mid-conversation would otherwise change the prefix on every turn and defeat the cache. This reorders the conversation, so it is opt-in (default `false`).
- **`cache_key`**: sets OpenAI's `prompt_cache_key` when the client didn't, which improves hit rates by steering similar requests to the same cache. `session` derives it from the [session affinity](./session-affinity.md) identity (so it works even when affinity itself is disabled); `router` uses one key per `(router, model group)`; `none` leaves it alone. A key supplied by the client is never overridden.
- **`retention`**: `24h` sets extended `prompt_cache_retention` for models that support it. `default` leaves it unset.

### Local servers

llama.cpp, vLLM, Ollama etc. reuse their own KV/prefix cache automatically, and what matters there is reaching the *same box* (and, for llama.cpp, the same slot). That's what [session affinity](./session-affinity.md) and [slot pinning](./llamacpp-slot-pinning.md) are for.

### Observability

Cached-token counts are read from the usage block of each response (OpenAI `prompt_tokens_details.cached_tokens`, Anthropic `cache_read_input_tokens` / `cache_creation_input_tokens`) and shown in the monitor and metrics, e.g. `1.8k of 2.0k prompt tokens cached`. This is the quickest way to verify the option is doing anything.

---
