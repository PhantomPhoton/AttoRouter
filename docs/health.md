# Health, pausing and draining

Each upstream is in exactly one **state**:

| State       | Meaning                                      | Takes new work?               |
| ----------- | -------------------------------------------- | ----------------------------- |
| `healthy`   | Probes passing                               | Yes                           |
| `unhealthy` | Failed probes or too many passive failures   | No                            |
| `unknown`   | Just started, not probed yet                 | No, until first probe (quick) |
| `paused`    | Administratively paused, nothing in flight   | No                            |
| `draining`  | Paused, but in-flight requests still running | No (finishing existing)       |

- **Active probes** run every `health.interval`. **Passive checks** count real request failures, so a box that dies between probes is detected on the next failing request. Hysteresis (`failure_threshold` / `recovery_threshold`) prevents flapping.
- **Pause** (UI button or `POST /admin/upstreams/{name}/pause`): stop assigning new work, let in-flight requests complete (state shows `draining`, then `paused`). **Resume** puts it back; it must pass a probe first.
- **Pause state lives in the config.** Pausing is `paused: true` on the upstream in `upstreams.yaml`; resuming is `paused: false`. There is no separate state store, so a restart can't disagree with the file.
- **Three ways to pause**, all equivalent: edit the file (or have Ansible template `paused: true`), or use the UI button / `POST /admin/upstreams/{name}/pause` on the admin listener, which make that one-line edit for you (preserving comments, atomic write) and then go through the normal hot reload. The UI and API actions therefore require `upstreams` to be editable (see [Config editing](./admin.md#config-editing)) and a writable file; otherwise they are disabled, and the UI shows the line to change instead.
- **Probe `none`.** With `probe: none` only real requests are judged. An upstream that trips `failure_threshold` is taken out of rotation for `interval`, then tried again; a single further failure takes it straight back out.
- **What counts as a passive failure:** a connect error, a timeout, an HTTP 5xx, or a stream that breaks or stalls. Client errors (4xx) never count against an upstream's health (they can still trigger a retry on another member).
- In-flight requests keep their slots and finish when an upstream is paused; `draining` is derived (paused, with requests still in flight) rather than stored.
- Pause/resume edits don't create `upstreams.yaml.bak.*` backups (that is for full editor saves), since they're a one-line change.
- Queued requests whose only eligible upstreams are paused or unhealthy keep waiting (until the client leaves, or until `queue.max_wait` if set), and state changes trigger a scheduler pass, so unpausing or recovering an upstream immediately drains the queue onto it.

---
