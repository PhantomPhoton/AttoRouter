# Routers

A router is an **ordered list of tiers**. Each tier is a set of upstreams plus rules for choosing within the tier and for when to give up on the tier and try the next one.

```yaml
routers:
  <name>:
    tiers:
      - upstreams: [A, B]
        select: first | random | round_robin | least_busy   # default: first
        fall_through: [unavailable]  # default. add `busy` to also spill when full
        busy_wait: 0s                # how long to wait for a slot before spilling (needs `busy`)
    queue: { max_wait: 0s, max_depth: 200 }   # 0s = wait until the client leaves
    retry: { attempts: 2 }           # extra attempts on other members after pre-first-byte failure
    max_request_size: 64MB           # largest request body; default 64MB
    session_affinity: { ... }        # see Session affinity
    context_check: { ... }           # see Context windows
    prompt_cache: { ... }            # see Prompt caching
```

### Request size and held bodies

`max_request_size` is the largest request body the router accepts (default `64MB`; `KB`, `MB` and `GB` are binary). A larger body is refused with `413 request_too_large`. Transcription uploads are read into memory up to this size, so a failed upload can be retried on another upstream.

The router holds at most `queue.max_depth × max_request_size` bytes of request bodies at once, counting queued and in-flight requests. A request that would go past that is refused with `429 request_buffer_full` and a `Retry-After`. Lowering either `queue.max_depth` or `max_request_size` lowers that bound. With the defaults it is 200 × 64MB.

### Definitions

- A member is **available** if its upstream is healthy, not paused, and the group has a member on it. (Slot capacity is not part of "available".)
- A member **fits** a request if the request's estimated token need is within the member's `context` (members without a `context` always fit). See [Context windows](./context-windows.md).
- A member is **eligible** if it is available *and* fits. Everything below (`select`, `fall_through`, the scheduling rule) operates on eligible members.
- A member is **free** if it is eligible and has an open slot.
- **`select`** picks among the *free* members of a tier:
  - `first`: list order (strict priority within the tier).
  - `random`: uniform random.
  - `round_robin`: rotate through the tier.
  - `least_busy`: lowest `in_flight / max_concurrent`, ties broken randomly.
- **`fall_through`** controls when the router moves past a tier:
  - `unavailable` (always in effect): no members of this tier are eligible (down, paused, or too small for the request), so go to the next tier.
  - `busy`: the tier has eligible members but none is free, and the request has been waiting at least `busy_wait`, so go to the next tier.

### The scheduling rule

For a request being considered, walk tiers in order:

1. No eligible members in the tier: continue to the next tier.
2. At least one free member: pick with `select`, assign, done.
3. Eligible members but none free:
   - If the tier has `busy` in `fall_through` and the request has waited at least `busy_wait`: continue to the next tier.
   - Otherwise: **stop and keep waiting.** The request is reconsidered when any slot frees or any health/pause state changes.

If the walk ends with nothing assigned, the request stays queued until a member can take it (or the client leaves). Set `queue.max_wait` to a positive duration to fail with `503` and `Retry-After` instead of waiting forever.

### Examples

**1. Always A unless unhealthy, then B**

```yaml
tiers:
  - upstreams: [A]
  - upstreams: [B]
```
If A is busy the request waits for A. If A goes unhealthy or is paused it goes to B.

**2. Always A unless busy, then B**

```yaml
tiers:
  - upstreams: [A]
    fall_through: [unavailable, busy]   # busy_wait defaults to 0s: spill immediately
  - upstreams: [B]
```
Set `busy_wait: 5s` for "only spill if A is still busy after 5 seconds": short jobs wait for the good GPU, long queues spill to the slower one.

**3. A or B unless both unhealthy, then C or D**

```yaml
tiers:
  - upstreams: [A, B]
    select: least_busy       # or random / round_robin
  - upstreams: [C, D]
    select: random
```

**4. Random between A, B, C, D**

```yaml
tiers:
  - upstreams: [A, B, C, D]
    select: random
```
