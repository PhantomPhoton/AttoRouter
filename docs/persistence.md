# Persistence

| What                                                                                          | Where                                 | Required?                |
| --------------------------------------------------------------------------------------------- | ------------------------------------- | ------------------------ |
| Definitions (upstreams, routers, models, keys)                                                | the config directory                  | Yes, the source of truth |
| Usage statistics (numbers only)                                                               | memory, flushed to `stats.json`       | On by default            |
| Response-id pins (ids and names only)                                                         | memory, saved to `response_pins.json` | Only with `state_dir`    |
| Request history, affinity pins, rate-limit counters, slot assignments, loaded-model snapshots | memory only                           | n/a                      |

If `state_dir` isn't writable or is unset, AttoRouter still runs fully in memory and forgets usage statistics and response pins on restart. Everything else is always in memory only and is forgotten on every restart. Deleting `state_dir` is always safe.

---
