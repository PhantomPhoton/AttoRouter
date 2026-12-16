# Configuration

The config is a **directory** (`--config`, default `./config`, or `$ATTOROUTER_CONFIG`) with one file per top-level section. [`config.example/`](../config.example) is a complete starting point.

| File | Holds | Required |
| --- | --- | --- |
| `server.yaml` | `server:` the service listener and `state_dir` | no |
| `admin.yaml` | `admin:` the admin listener, and which files the UI may write | no |
| `stats.yaml` | `stats:` usage-statistics tiers | no |
| `adapters.yaml` | `adapters:` API-adapter strictness | no |
| `response_pins.yaml` | `response_pins:` Responses-id pinning | no |
| `upstreams.yaml` | `upstreams:` | no (see below) |
| `routers.yaml` | `routers:` | no |
| `models.yaml` | `models:` | no |
| `keys.yaml` | `keys:` | no |

**Nothing is required**: an empty directory starts (a fresh volume, say) with the defaults and no upstreams. It warns that every request will fail, and you add the first upstream, router and model group on the Manage page when `admin.allow_config_edit` allows it, or by writing the files. Each file starts with its own key (`upstreams.yaml` begins `upstreams:`) and holds nothing else; an empty or missing optional file means defaults. Splitting by section lets you hand some files to a tool such as Ansible and leave others to the UI (see [Config editing](./admin.md#config-editing)). All the files are validated together, so a model group in `models.yaml` can refer to an upstream in `upstreams.yaml`, and problems are reported with the file they came from. `*.yaml` files with other names (a typo such as `upstream.yaml`) are reported as warnings, not silently ignored.

A condensed example, with every section explained below (each top-level key goes in its own file):

```yaml
server:
  host: 0.0.0.0
  port: 4000
  state_dir: /var/lib/attorouter       # optional: where stats.json and response_pins.json are kept: counters and id-to-upstream mappings only, never prompts or replies

admin:                                 # separate listener for the UI and /admin API; no auth of its own, see below
  enabled: true                        # false: no admin listener at all, run purely from the files
  host: 127.0.0.1
  port: 4001
  allow_config_edit: false             # false | true (every file but admin.yaml) | [upstreams, keys]: files the UI may write
  config_backups: 10                   # <file>.bak.<ts> copies kept by editor saves
  metrics: false                       # serve Prometheus /metrics on this listener
  key_prefix: sk-attorouter-           # what keys generated in the UI start with

stats:
  tiers:                               # usage graphs, saved to <state_dir>/stats.json
    - { bucket: 1h, retention: 30d }   # hourly buckets for 30 days...
    - { bucket: 1d, retention: 1y }    # ...and daily buckets for a year

# ---------------------------------------------------------------- upstreams
upstreams:
  - name: gpu-box
    type: ollama                       # ollama | openai | anthropic
    base_url: http://gpu-box.lan:11434
    max_concurrent: 1                  # <- the important one
    models: [ "llama3.1:70b", "qwen2.5:32b" ]   # optional allow-list

  - name: spare-3090
    type: openai                       # llama.cpp / vLLM / LM Studio / etc.
    base_url: http://rig2.lan:8080/v1
    max_concurrent: 2

  - name: cloud
    type: openai
    base_url: https://api.openai.com/v1
    api_key: ${OPENAI_API_KEY}
    max_concurrent: 8

# ------------------------------------------------------------------ routers
routers:
  local_then_cloud:                    # gpu-box; cloud only if gpu-box is down or paused
    tiers:
      - upstreams: [gpu-box]
      - upstreams: [cloud]
    queue: { max_wait: 0s, max_depth: 200 }   # 0s = wait until the client leaves
    session_affinity: { enabled: true }
    prompt_cache: { enabled: true, anthropic: { auto_cache_control: true }, openai: { system_first: true } }

  fast_then_spare_when_busy:           # gpu-box; spare-3090 if gpu-box is still busy after 5s
    tiers:
      - upstreams: [gpu-box]
        fall_through: [unavailable, busy]
        busy_wait: 5s
      - upstreams: [spare-3090]

  local_pool_then_cloud:               # share load across both local boxes; cloud only if both are down
    tiers:
      - upstreams: [gpu-box, spare-3090]
        select: least_busy
      - upstreams: [cloud]

# ------------------------------------------------------------ model groups
models:
  - name: llama-70b                    # what clients put in "model"
    router: local_then_cloud
    members:
      - { upstream: gpu-box, model: "llama3.1:70b", context: 16384 }    # as actually loaded, not the model's maximum
      - { upstream: cloud,   model: "gpt-4o-mini",  context: 128000 }

  - name: qwen
    router: fast_then_spare_when_busy
    members:
      - { upstream: gpu-box,    model: "qwen2.5:32b" }
      - { upstream: spare-3090, model: "qwen2.5-32b-instruct" }

  - name: coder
    router: local_pool_then_cloud
    members:
      - { upstream: gpu-box,    model: "qwen2.5:32b" }
      - { upstream: spare-3090, model: "qwen2.5-coder-32b-instruct" }
      - { upstream: cloud,      model: "gpt-4o" }

# -------------------------------------------------------------- access keys
keys:
  - name: kitchen-assistant
    key: ${KITCHEN_KEY}                # or "sha256:<hex>"
    priority: 100                      # higher wins
  - name: nightly-batch
    key: sha256:9f86d081884c7d659a2feaa0c55ad015...
    priority: 1
    models: [ llama-70b ]              # optional allow-list of model groups
```

### Rules

- **Secrets.** Any string may reference `${ENV_VAR}` or `${file:/run/secrets/name}`. The UI never shows resolved values.
- **Durations** use `500ms`, `10s`, `5m` (minutes), `1h`, `30d`, `2w` or `1y` (365 days).
- **Validation.** The file is validated on load with a strict schema: unknown fields are errors, references (router names, upstream names, models) are checked, and tier members that can never serve a group's models are warned about. `attorouter check` runs this without starting the server.
- **Hot reload.** Config changes (a file edit by Ansible, or a save from the UI) are loaded as an immutable snapshot and swapped atomically. In-flight requests finish on the snapshot they started with. Invalid config is rejected and the previous config stays active; the error is shown in the UI and logs. Upstreams, routers, model groups, keys, `adapters` and `admin.allow_config_edit` / `config_backups` / `metrics` / `key_prefix` all apply live: slot counts, health and session pins carry over by name, queued requests are re-bound to their model's new definition (or failed with `model_removed` if it is gone), and a removed upstream finishes its in-flight requests. Only listener addresses (`server`, the rest of `admin`), `stats` and `response_pins` need a restart; the reload reports which.

---
