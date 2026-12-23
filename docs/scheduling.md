# Scheduling and queueing

There is **one global scheduler** (not one queue per router), because upstream capacity is shared across routers and model groups. A request for `llama-70b` and one for `coder` may both want `gpu-box`; priority is honored between them.

- **Order:** highest effective priority first, FIFO within equal priority.
- **Dispatch:** on any event (request arrives, slot released, upstream health changes, pause/unpause, config reload) the scheduler walks the waiting list in order and tries to place each request using its router's rules.
- **Head-of-line blocking is avoided.** A high-priority request that can't be placed (its upstreams are full) does not stop a lower-priority request from taking a free slot elsewhere.
- **No preemption.** In-flight inference is never interrupted for a higher priority request; it just goes first in line.
- **Strict priority, no aging.** A steady stream of high-priority requests can keep low-priority ones waiting until those clients leave (or until `queue.max_wait`, if set). Put batch work on a low-priority key and it runs when the system is quiet.
- **Bounds.** Each router has `queue.max_depth` (a full queue returns `429` `queue_full` with `Retry-After`) and an optional `queue.max_wait` (default `0s` = wait until the client leaves or a member can take the request; a positive duration returns `503` `no_available_upstream` or `queue_timeout` with `Retry-After`). A client that disconnects while queued is dropped from the queue.
- **Nothing is available.** If a router has no available member in any tier, requests queue until an upstream becomes healthy and unpaused (or until `max_wait`, if set), rather than failing immediately. The monitor shows these as `waiting for an available upstream`.
- **Client demotion.** A client may send `X-AttoRouter-Priority: <n>` to **lower** its own request's priority below its key's priority (never raise). Useful for scripts that share a key with an interactive app.
- **Held bodies.** Each router keeps at most `queue.max_depth × max_request_size` bytes of request bodies in memory. See [Routers](./routing.md#request-size-and-held-bodies).
- **Retries.** If an attempt fails *before the first response byte* (connect error, timeout, 4xx, 5xx), the request is re-queued excluding that member, up to `retry.attempts` — another box may still accept what this one refused (context, unloaded model, overload). Connect errors, timeouts and 5xx (plus Anthropic 429) also count as passive health failures; plain 4xx do not. Once bytes have been sent to the client there is no retry; the stream ends with an error.

---
