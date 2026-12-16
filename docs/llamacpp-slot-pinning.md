# llama.cpp slot pinning

`llama-server` keeps a separate prompt (KV) cache per slot (`--parallel N`), and a follow-up turn only reuses its cache if it lands on the slot that holds it. Session affinity sends a conversation to the same *box*; `slot_pinning: true` on an `openai` upstream goes one step further and names the *slot*.

- Set `max_concurrent` to the server's `--parallel`. Every in-flight request then corresponds to one busy slot, and AttoRouter sends `id_slot` (and `cache_prompt: true`) on `/v1/chat/completions` and `/v1/completions`, including requests that came in as Anthropic or Ollama calls. A client that sets `id_slot` itself is left alone.
- A session gets the slot it used last if that is free; otherwise a slot no session owns; otherwise the least recently used one. Anonymous requests (no session identity) prefer unowned slots too, so they do not evict a conversation's cache while there is room.
- Two concurrent requests are never given the same slot, and a slot is released the moment its request ends. If every slot looks busy (for example right after the slot count changes in a reload), no `id_slot` is sent and the server chooses.
- Session identity is the same one affinity uses (`session_affinity.keys`; the default `conversation` fingerprint works with clients that send no id), and it is used even when `session_affinity.enabled` is `false`. Enable affinity as well to keep a session on the same upstream.
- State is a few integers per slot plus hashed session ids, in memory only. The monitor shows `slot N` (and whether it was the session's cached slot) in a request's routing line.
- `slot_pinning` is rejected on other upstream types, and `attorouter check` warns if `max_concurrent` is `1`.

