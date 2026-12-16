# Session affinity

When a conversation is continued, the upstream that served the previous turn probably still has the prompt prefix in its **KV / prefix cache** (llama.cpp slot cache, Ollama's loaded context, vLLM prefix caching). Sending the next turn to a different box throws that away and re-processes the entire history. Session affinity makes a session **prefer the same member** when the router has a choice.

Affinity is a **tiebreak inside a tier**. It never overrides tier order, `fall_through`, or health: the router decides *which tier* serves the request exactly as it otherwise would, and affinity only influences *which member of that tier* is picked.

Configured per router:

```yaml
session_affinity:
  enabled: true
  keys:                          # first key that yields a value is used
    - header:X-Session-Id
    - body:user                  # OpenAI "user" field
    - conversation               # fallback: fingerprint of system prompt + first user message
  scope: per_key                 # a session id is scoped to the access key (default) | global
  ttl: 30m                       # forget a pinning after this much inactivity
  busy_wait: 10s                 # how long to hold a request for its busy pinned member
  repin: true                    # pin the session to whichever member actually served it
```

Semantics:

1. Identify the session using `keys`, in order. No session identity means normal routing.
2. Route as usual to find the serving tier (see [the scheduling rule](./routing.md#the-scheduling-rule)). Then, **within that tier**, with `P` being the member the session is pinned to (per `router + model group + session`):
   - `P` is in this tier, **free**: pick `P`, ignoring the tier's `select` policy.
   - `P` is in this tier, **available but busy** while other members are free: hold the request for up to `busy_wait` for `P` to free up, then fall back to the tier's `select` policy.
   - `P` is in this tier, **unavailable** (unhealthy, paused, removed from config): ignore the pin; use `select`.
   - `P` is in a **different tier**: ignore the pin; use `select`.
3. After assignment, re-pin the session to the member that actually served it (if `repin`).
4. Pins expire after `ttl` of inactivity. They live in memory only and are advisory, so losing them on restart is harmless.

Notes:

- **Affinity is only useful where a tier has more than one member.** With strict failover tiers (`[A]`, then `[B]`), tier order already decides and affinity has nothing to break ties between. To make a session stick across A and B, put them in the same tier (`upstreams: [A, B]`) and let affinity and `select` do the rest.
- **A consequence of tier-first:** if a session was pinned to `B` (a lower tier) while `A` was down, it goes back to `A` once `A` recovers, because `A`'s tier wins.
- While the request is held for a busy `P`, the tier's own `fall_through` rules still apply. If the tier is configured to spill on `busy` after `busy_wait`, the shorter of the two waits wins.
- `conversation` fingerprinting is what makes this work with clients that send no session identifier (most chat UIs). It hashes `(model group, system prompt, first user message)`, so every turn of a conversation maps to the same value.
- The monitor shows a pinned assignment as `routed to gpu-box (session affinity)`, and the Manage page lists active pins.

---
