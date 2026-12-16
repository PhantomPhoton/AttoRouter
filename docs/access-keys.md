# Access keys and priority

```yaml
keys:
  - name: kitchen-assistant
    key: ${KITCHEN_KEY}        # plaintext (via env/file) or "sha256:<hex>"
    priority: 100
    models: [ llama-70b ]      # optional allow-list of model group names (only groups, not routers); default: all
    max_concurrent: 2          # optional cap on this key's in-flight requests
    rate_limit:                # optional; leave any out for no limit of that kind
      requests_per_minute: 60
      tokens_per_minute: 100000
      tokens_per_day: 2000000
    capture_bodies: false      # stream prompts and responses for this key's requests to the admin monitor (see below)
    enabled: true
```

- Clients send `Authorization: Bearer <key>` (OpenAI style); `x-api-key` is also accepted.
- **Priority** is an integer, higher wins. Conventions: `100` interactive, `10` default, `1` background batch.
- Keys can be stored as SHA-256 hashes so the config file in git never contains a secret: `attorouter hash-key` prints the hash, and the UI's "new key" button shows the plaintext exactly once and writes only the hash. Generated keys look like `sk-attorouter-<43 random characters>`; change the default with `admin.key_prefix` (applies live), or type a different prefix in the "new key" form for one key. The prefix is a convenience for recognising keys (and for secret scanners); it adds no security, and keys you write yourself can be anything.
- The optional per-key `max_concurrent` stops a single runaway script from filling every slot.
- **`rate_limit`** is for sharing a key or containing a runaway script, as opposed to `max_concurrent`, which bounds load. A request over a limit gets `429 rate_limit_exceeded` (in the client's own error format) with a `Retry-After` header, and never reaches the queue or an upstream. Counts are a sliding window held in memory (a few hundred integers per key) and reset on restart. Requests are counted when admitted; tokens (prompt plus completion, estimated when an upstream reports none) are charged when a request *finishes*, so one request may overshoot a token limit and the key is refused from the next one. Limits are hot-reloadable, editable on the Manage page, and refusals appear as `attorouter_rate_limited_total` in `/metrics`.
- **No keys means no access.** With no keys configured, every request is refused with `401 no_access_keys` (health checks still answer), and `attorouter check` and the startup log say so. A fresh install is closed until you create a key.
- **Open access is explicit.** To accept unauthenticated clients, add a key with an **empty secret**:

  ```yaml
  keys:
    - { name: guests, key: "", priority: 1, models: [ llama-70b ] }
  ```

  An open key takes any request that sends no key, or a key that matches no other key (SDKs insist on sending *something*, so any token works), and it carries its own `priority`, `models`, `max_concurrent`, `rate_limit` and `enabled`. Real keys are matched first and are never downgraded to it, and a *disabled* key stays refused rather than falling through to the open one. There can be only one open key, and a warning names it (and the address it is exposed on). An empty secret has to be written as `""`: a `${ENV}` or `${file:...}` reference that resolves to nothing is rejected, so an unset secret can't open the gateway by accident. Open keys show as `open` on the Manage page and can't be rotated.
- The monitor and logs always show the key **name**, never the secret.
- **`capture_bodies`** (default `false`) streams the prompts and responses of this key's requests to the admin monitor over the WebSocket, live only (nothing is stored, not even in memory). See [Viewing prompts and responses](./live-monitor.md#viewing-prompts-and-responses-per-key).

---
