# Model groups

A **model group** is the public name clients use. It lists **members**, each being an `(upstream, upstream model name)` pair. This handles the "Group C = Model A on Service A *or* Model B on Service B" case, including different underlying names for the same logical model.

```yaml
models:
  - name: llama-70b
    router: local_then_cloud
    members:
      - { upstream: gpu-box, model: "llama3.1:70b" }
      - { upstream: cloud,   model: "gpt-4o-mini" }
```

- **The router can only choose among members.** A tier listing an upstream with no member for the requested group contributes no candidates, so a request is never routed to an upstream that doesn't have the model.
- The model name is **rewritten** per member before forwarding (`llama-70b` becomes `llama3.1:70b`).
- **A member's `model` defaults to the group's name** when omitted. This is the common case when the group is named after the real model and the upstreams all call it the same thing:

  ```yaml
  - name: "llama3.1:8b"
    router: local_pool_then_cloud
    members:
      - { upstream: gpu-box }                        # forwards "llama3.1:8b"
      - { upstream: spare-3090 }                     # forwards "llama3.1:8b"
      - { upstream: cloud, model: "gpt-4o-mini" }    # different name, so spelled out
  ```

  A bare upstream name is also accepted as a member shorthand (`members: [ gpu-box, spare-3090 ]`). Upstream names can't contain `/`, which is how this is told apart from the `upstream/model` form below.
- A group with a single member is just "expose this model". Shorthand:

  ```yaml
  - { name: qwen, router: local_then_cloud, members: [ "gpu-box/qwen2.5:32b" ] }
  ```
- **`kind`** is optional and defaults to **unrestricted**: any endpoint may use the group. Set it to one value or a list (`chat`, `embedding`, `rerank`, `transcription`, `speech`, `image`) to limit which endpoints may use the group; a mismatched request gets a clean `400` instead of being forwarded to a server that can't handle it, and native-API model listings (such as Ollama's `/api/tags`) only show matching groups. See [Client API](./client-api.md).
- **`context`** (optional, tokens) is the context window this member *actually runs with*, used to keep requests away from members they won't fit in. See [Context windows](./context-windows.md). Can be set per member or as a default on the upstream.
- **`capabilities`** (optional: any of `tools`, `vision`, `thinking`, `audio`) says what the model can do, when you know better than the upstream reports; set per member, or on the group as the default. See [Capabilities](./capabilities.md).
- `GET /v1/models` returns the groups visible to the calling key. Each carries the group's **context window** when every member's is known (set, or discovered with `context: auto`): the largest of its members', since the router sends a long request to the member it fits. It is given as `context_length` (OpenRouter, Unsloth), `max_context_length` (LM Studio) and `max_model_len` (vLLM), and as `max_input_tokens` in the Anthropic shape. A group with a member of unknown window reports none, because nothing limits it. It also lists the group's [capabilities](./capabilities.md). `POST /api/show` reports it for Ollama clients as `model_info["attorouter.context_length"]`.

---
