# Concepts

```
 client ──(access key)──▶  AttoRouter
                              │
                              ├─ auth ─▶ queue ─▶ router ─▶ upstream slot ─▶ upstream
                              │                                      ▲
                              │                    affinity + health + pause + capacity
                              └─ live monitor (websocket) sees every state change
```

| Term            | Meaning                                                                                                                               |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| **Upstream**    | One backend server (endpoint + credentials + `max_concurrent` + health settings).                                                     |
| **Model group** | A public model name that clients ask for. Maps to one or more `(upstream, upstream-model)` members and names a router.                |
| **Router**      | The policy that picks which member serves a request: ordered tiers, selection policy, queue limits, session affinity, prompt caching. |
| **Access key**  | A client credential with a name and a priority.                                                                                       |
| **Slot**        | One unit of an upstream's `max_concurrent`. A request holds a slot for its whole life, including while streaming.                     |

A request for model `M` with key `K` flows like this:

1. Authenticate `K`, check `K` is allowed to use `M`.
2. Enqueue in the global scheduler with `K`'s priority.
3. Whenever capacity changes, the scheduler walks the waiting requests in priority order and asks each request's router for a target (see [Scheduling](./scheduling.md)).
4. Assign a slot, apply the router's [prompt caching](./prompt-caching.md) hints for that upstream, forward the request, stream the response back, release the slot.
5. On a failure before the first response byte (including upstream 4xx/5xx), mark the attempt failed and (bounded) retry on another eligible member.

---
