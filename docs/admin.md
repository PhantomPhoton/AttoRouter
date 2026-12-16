# Admin listener and UI

AttoRouter runs **two separate HTTP listeners**, in one process:

| Listener | Default address  | Serves                                                                                                          |
| -------- | ---------------- | --------------------------------------------------------------------------------------------------------------- |
| Service  | `0.0.0.0:4000`   | The client API (`/v1/...`, Ollama-native, Anthropic) and `/healthz`. Access keys required.                      |
| Admin    | `127.0.0.1:4001` | The UI, the `/admin/...` API, the admin WebSocket, `/metrics` and `/healthz`. **No authentication of its own.** |

The two never share routes: nothing administrative exists on the service port, and a client key means nothing on the admin port. Handing out the service address to clients and apps exposes no admin surface at all.

```yaml
admin:
  enabled: true
  host: 127.0.0.1                      # or `socket: /run/attorouter/admin.sock` to listen on a unix socket instead
  port: 4001
  allow_remote: false                  # must be true to bind a non-loopback address
  allowed_hosts: ["*"]                 # Host names accepted; "*" = any (the default). List names to filter, e.g. [admin.example.lan]
  allow_config_edit: false
```

**Authentication is left to you.** AttoRouter has no admin password. To reach the UI from other machines, put a reverse proxy in front of the admin listener and let it do the authentication (basic auth, OIDC/SSO via oauth2-proxy or Authelia, mTLS, a VPN, a Tailscale ACL, whatever you already run). For example with nginx:

```nginx
server {
    listen 443 ssl;
    server_name attorouter.example.lan;

    auth_basic           "AttoRouter admin";
    auth_basic_user_file /etc/nginx/attorouter.htpasswd;

    location / {
        proxy_pass         http://127.0.0.1:4001;
        proxy_set_header   Host $host;                    # keep: AttoRouter checks it
        proxy_http_version 1.1;
        proxy_set_header   Upgrade $http_upgrade;         # needed for the live monitor WebSocket
        proxy_set_header   Connection "upgrade";
        proxy_read_timeout 1h;
    }
}
```

in the config (and, if you want the Host filter below, `allowed_hosts: [attorouter.example.lan]`). The UI uses relative URLs, so it also works under a path prefix.

Because the admin listener trusts whoever can reach it, it is locked down by default:

- **Loopback only.** It binds `127.0.0.1` by default. Binding anything else makes startup **fail** unless `allow_remote: true` is set (and then logs a warning on every start). A unix socket avoids the TCP exposure entirely.
- **Origin check, and an optional Host filter.** Even on loopback, a malicious web page in your browser could try to talk to `localhost:4001`. The admin listener always rejects state-changing requests and WebSocket upgrades whose `Origin` doesn't match the `Host` (CSRF). `admin.allowed_hosts` defaults to `["*"]`, which accepts any `Host` header, so it works behind a proxy or by IP without configuration. List names (`allowed_hosts: [admin.example.lan]`) and it rejects any other `Host` apart from `localhost`, `127.0.0.1` and `::1`, which also defends against DNS rebinding (a page re-pointing its own hostname at your admin address); worth doing when the listener is reachable from browsers you don't control.
- **Read-only unless enabled.** `allow_config_edit` defaults to `false`, so an exposed admin listener can't change config by default. It can also be a list of the files the UI may write; see [Config editing](./admin.md#config-editing).

**Turning the admin UI off.** If you manage everything through the config files (Ansible, git, a text editor), set `admin.enabled: false`. **No admin listener is started: no second port, no UI, no admin API, no WebSocket.** The only thing listening is the service port, with access keys. This is the smallest-surface way to run AttoRouter. What you give up and what you keep:

- Gone: the live monitor, the Usage page, the UI/API pause button (set `paused: true` in the file instead, which hot-reloads), config editing, and prompt/response viewing (`capture_bodies` has nothing to stream to, and `attorouter check` warns if it's set).
- Kept: all routing and scheduling behaviour, hot-reload on file change, `GET /healthz` on the service port, and usage statistics, which are still counted and written to `stats.json` where you can read them directly.
- `/metrics` is served by the admin listener, so it is unavailable with the admin UI off.

### Pages

The UI is plain HTML and vanilla JavaScript shipped inside the package: no framework, no bundler, no CDN, and it works fully offline.

- **Monitor:** upstream cards (state, slots in use, loaded models) and the live request table, with a live prompt/response view for keys with body capture on.
- **Usage:** token and request graphs by key, model group, router or upstream over the retained range (see [Usage statistics](./usage.md)).
- **Manage**, with a tab for every part of the config (everything that changes the config needs config editing enabled):
  - **Models:** model groups with their members and live state, and New / Edit / Delete.
  - **Routers:** each router's tiers, queue, retry, affinity and cache settings, which model groups use it, and New / Edit / Delete.
  - **Upstreams:** state and slots, and New / Edit / Delete for upstreams.
  - **Keys:** list, create, rotate (plaintext shown once), enable/disable, edit (priority, models, limits, body capture) and delete.
  - **Dry run:** "what would happen right now?" for a model, key and request size: which tier and member would take it, or why nothing can. Sends nothing.
  - **Sessions:** active affinity pins and what they're pinned to.
  - **Server, Admin, Stats, Adapters, Response pins:** a form for each of `server.yaml`, `admin.yaml`, `stats.yaml`, `adapters.yaml` and `response_pins.yaml`, working like the other tabs: only what you change is written (comments stay, a blank setting returns to its default) and the result says what applied live and what needs a restart. Which files this page may write is `admin.allow_config_edit` itself, shown on the Admin tab as *Editing from this page*; `admin.yaml` has to be listed by name before the page can change it.
  - **Raw YAML:** a file picker and YAML editor with validation, for any of the files.

  Upstreams, routers and model groups are added and edited in a form: required settings first, the rest with their defaults as placeholders, rarely-used ones under *Advanced settings*, and fields that only apply to one upstream type (`anthropic_version`, `slot_pinning`, ...) shown only for it. Upstream and router pickers offer what exists, and a model group member's *Model on it* is a dropdown of the models its upstream reports right now (`/v1/models`, or `/api/tags` for Ollama; limited to the upstream's `models` allow-list; a server that lists a model once per quantisation, such as Unsloth Studio with its `quant` field, gets one `model:quant` entry for each, next to the bare name), with *other…* to type one it doesn't list. If the upstream can't be reached the field is a plain text box and says why. Saving writes only what you changed: a setting left at its default is not added to the file, one you blank is removed, and comments and anything the form doesn't know about stay as they were. *Edit as YAML* swaps the form for the entry's raw YAML. Every change is validated against the whole config first, so deleting something that is still referenced (an upstream in a router tier, a router in a model group) is refused with the reasons. Listener changes still need a restart, which is done outside the UI.

### Config editing

Which files the UI and admin API may write is set by `admin.allow_config_edit` in `admin.yaml`:

```yaml
admin:
  allow_config_edit: false                      # default: read-only
  allow_config_edit: true                       # every file except admin.yaml
  allow_config_edit: [upstreams, models, keys]  # exactly these files
```

- **Per-file, so ownership can be split.** A typical split: Ansible owns `server.yaml`, `admin.yaml`, `stats.yaml` and `upstreams.yaml` (where the infrastructure is), and the UI owns `models.yaml`, `routers.yaml` and `keys.yaml`, with `allow_config_edit: [models, routers, keys]`. Anything not listed is read-only in the UI: its tabs and buttons are disabled, with the reason shown, and the API answers `403`.
- **`admin.yaml` has to be named.** `true` deliberately leaves it out, because it holds this very switch (and the allowed hosts): a UI that could edit it could grant itself more. Listing `admin` works but raises a warning.
- **Pausing is an edit of `upstreams.yaml`.** If Ansible owns that file, pause/resume in the UI is off too (the UI shows the line to change instead).
- A file also has to be **writable on disk** (or its directory, for a file that doesn't exist yet: the first key created from the UI creates `keys.yaml`). A read-only mount is detected and the UI is disabled for those files.
- Every edit is:
  1. validated, together with all the other files, **before** writing: a change that would leave the config invalid (deleting an upstream a router still uses) is refused with the reasons and nothing is written,
  2. written **atomically** (temp file + rename) after saving a timestamped backup (`upstreams.yaml.bak.<ts>`, the last `config_backups` kept),
  3. **comment- and ordering-preserving** (via `ruamel.yaml`), so a hand- or Ansible-managed file isn't mangled,
  4. applied with the normal hot-reload path.
- `${ENV}` references stay unresolved in the editor. Literal secrets are masked in the read-only view.
- The directory is also watched, so external changes (Ansible, `git pull`) reload automatically. If a tool updates several files, a reload that catches them half-written (a model group naming an upstream that has not landed yet) is rejected and the running config kept; the next file change retries, so it converges.
- If a deployment tool overwrites a file, UI edits to it are lost on the next run. Pick one writer **per file**.

### Admin API

Served **only by the admin listener**, under `/admin`. It has no authentication of its own; see above.

```
GET   /admin/state                       snapshot of upstreams, queue depth, config status
GET   /admin/ws                          live websocket
GET   /admin/upstreams                   upstream states
POST  /admin/upstreams/{name}/pause
POST  /admin/upstreams/{name}/resume
GET   /admin/models                      model groups and their resolved members
POST  /admin/route/dry-run               which member would serve a request right now, and why
GET   /admin/sessions                    active affinity pins
GET   /admin/stats                       usage time series (by key / group / router / upstream)
GET   /admin/stats/raw                   the stats.json contents
GET   /admin/config                      the config files and which of them are editable
GET   /admin/config/{file}               one file's YAML, plus "data" (its settings) for server/admin/stats/adapters/response_pins (file: server, admin, stats, adapters, response_pins, upstreams, routers, models, keys)
PUT   /admin/config/{file}               validate + save + reload (if the file is in allow_config_edit): {"text": <YAML>, "etag": ...}, or for server/admin/stats/adapters/response_pins {"data": {...}} to change just those settings (null removes one)
POST  /admin/config/{file}/validate      validate posted YAML as that file, without saving
GET   /admin/upstreams/{name}/models      the model names that upstream reports right now (502 with the reason if it can't be asked)
GET   /admin/forms                       the field definitions the Manage forms are drawn from
GET   /admin/entries/{section}/{name}    one upstream / router / model group as {"text": <YAML>, "data": {...}} (section: upstreams, routers, models)
POST  /admin/entries/{section}           add one: {"name": ..., "text": <YAML>} or {"name": ..., "data": {...}}
PUT   /admin/entries/{section}/{name}    {"text": <YAML>} replaces it; {"data": {...}} changes just those settings (null removes one)
DELETE /admin/entries/{section}/{name}   remove one (refused if still referenced)
GET   /admin/keys                        keys (never plaintext)
POST  /admin/keys                        generate a key (optional "prefix"), returns the plaintext once
PATCH /admin/keys/{name}                 edit a key's settings
DELETE /admin/keys/{name}                remove a key
POST  /admin/keys/{name}/rotate          issue a new secret, returns the plaintext once
GET   /healthz                           liveness (no auth; served on both listeners)
GET   /metrics                           Prometheus (admin listener, when admin.metrics is true)
```

---
