# How it differs from LiteLLM

LiteLLM is excellent and very broad, but it is aimed at teams that need a hosted proxy with budgets, virtual keys, an enterprise feature matrix, and a Postgres database. For a home lab the pain points are different. AttoRouter's bets:

| Area                         | LiteLLM (typical setup)                        | AttoRouter                                                                                                                   |
| ---------------------------- | ---------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| State / dependencies         | Postgres (and often Redis) for keys, UI, spend | Single process; YAML is the source of truth; usage numbers in one small JSON file                                            |
| Concurrency model            | Rate limits (RPM/TPM)                          | **Slots**: `max_concurrent` per upstream, real queueing, because a local GPU is a serial resource                            |
| When everything is busy/down | Error or retry then fail                       | **Queue and wait** (bounded), then serve when something returns                                                              |
| Request priority             | Not a first-class concept                      | Per-key priority; high priority jumps the queue                                                                              |
| Maintenance                  | Remove from config / redeploy                  | **Pause + drain** via `paused: true` (UI button, API or Ansible), hot-reloaded, no redeploy                                  |
| Backend cache locality       | None                                           | **Session affinity** to reuse the backend's KV/prefix cache                                                                  |
| Upstream prompt caching      | Per-provider toggles                           | A **router option** that adds the right hints per upstream (Anthropic `cache_control`, OpenAI prefix hygiene and cache keys) |
| Observability                | Logs / external callbacks                      | Built-in **live websocket monitor** of the request lifecycle                                                                 |
| Config                       | Large surface, many providers                  | Small, validated schema with sane defaults, `attorouter check` to lint                                                       |
| Footprint                    | Large dependency tree                          | Handful of deps, no Node build step                                                                                          |

---
