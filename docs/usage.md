# Usage statistics

AttoRouter keeps token and request counts in memory, bucketed by time, and writes them to a `stats.json` file every so often. The admin UI turns them into usage graphs ("tokens per hour for the last 30 days, or per day for the last year, by key").

```yaml
stats:
  enabled: true
  file: stats.json          # relative to server.state_dir
  flush_interval: 5m        # how often the in-memory stats are written to the file
  tiers:                    # resolutions, finest first (these are the defaults)
    - { bucket: 1h, retention: 30d }
    - { bucket: 1d, retention: 1y }
```

Each **tier** keeps its own buckets of `bucket` size for `retention`, so you can have fine detail for recent history and a cheap long tail: hourly for a week, daily for a month and weekly for a year is `[ { bucket: 1h, retention: 1w }, { bucket: 1d, retention: 30d }, { bucket: 1w, retention: 1y } ]`, about 250 buckets in all. Every finished request is added to the current bucket of every tier; there is no rollup job. Tiers must be listed finest first, and each must keep data longer than the one before. The config check rejects a total of more than 20,000 buckets.

### What is counted

For each bucket, separately for each **key**, **model group**, **router** and **upstream** (four independent rollups, not a cross-product, which keeps the file small and bounded):

| Counter             | Meaning                                                               |
| ------------------- | --------------------------------------------------------------------- |
| `requests`          | Requests finished in this bucket                                      |
| `failed`            | Requests that failed (error, timeout, queue timeout) or were rejected |
| `cancelled`         | Requests the client abandoned                                         |
| `prompt_tokens`     | Input tokens                                                          |
| `completion_tokens` | Output tokens                                                         |
| `cached_tokens`     | Prompt tokens served from the upstream's prompt cache                 |
| `estimated`         | Requests whose token counts were estimated rather than reported       |

The `upstream` rollup counts only requests that actually reached that upstream, so a retried request counts against each upstream it touched, while the `key`, `group` and `router` rollups count it once.

- **Where tokens come from:** the `usage` block in the upstream's response. For streaming requests to OpenAI-style upstreams AttoRouter asks for usage in the stream (`stream_options.include_usage`) and removes the extra chunk again if the client didn't ask for it. If an upstream reports no usage, the prompt is estimated with the member's [tokenizer](./context-windows.md), the reply is estimated as one token per streamed event (or reply length / 3 for a non-streaming reply), and the request is counted in `estimated`. Set `stream_usage: false` on an upstream that rejects `stream_options`.
- **Which bucket:** the time the request finished, in each tier's buckets. Boundaries are in UTC and aligned to the epoch, so a `1d` bucket is a UTC day; buckets of whole weeks start on Monday (UTC). The UI converts to your local time zone.
- **Names, not IDs.** Stats are keyed by the names in the config. Removing something keeps its history (shown as "removed" in the UI); renaming it starts a new series.
- **Only numbers.** Stats never contain prompt or response text, only counters, so they are safe to keep on disk and to back up.

### Persistence

- Stats live in memory and are flushed to `stats.json` every `flush_interval` and on clean shutdown. A crash loses at most one interval.
- Writes are atomic (temp file, then rename), so a crash mid-write can't corrupt the file. Buckets older than their tier's `retention` are dropped at flush time.
- On startup the file is loaded, so graphs survive restarts. A file that can't be parsed is moved aside (`stats.json.corrupt-<timestamp>`) and a fresh one started, with a warning.
- Changing the tiers is safe. A tier whose bucket size is unchanged keeps its data. A bucket size that is new, and a whole multiple of a saved one, is built from the finest saved tier that divides it (adding a daily tier to an hourly-only file gives you daily history for what was recorded). A saved tier that is no longer configured is dropped, and a copy of the old file is kept as `stats.<timestamp>.json`.
- Without a writable `state_dir`, stats are memory-only, and the UI says so.
- The file is plain JSON with a `version` field, so it can be read by other tools:

  ```jsonc
  { "version": 2, "updated": 1765690000,
    "tiers": [
      { "bucket_seconds": 3600, "retention": 2592000,
        "buckets": [
          { "t": 1765688400,
            "key":      { "kitchen-assistant": { "requests": 42, "prompt_tokens": 91000, "completion_tokens": 12000, "cached_tokens": 60000, "failed": 0, "cancelled": 1, "estimated": 0 } },
            "group":    { "llama-70b": { "...": 0 } },
            "router":   { "local_then_cloud": { "...": 0 } },
            "upstream": { "gpu-box": { "...": 0 } } }
        ] },
      { "bucket_seconds": 86400, "retention": 31536000, "buckets": [ /* same shape, one per day */ ] }
    ] }
  ```

### Usage page and API

The **Usage** page graphs the retained range:

- Pick the **breakdown** (key, model group, router or upstream), the **metric** (total tokens, prompt, completion, cached, requests, failures) and the **range** (last 24 hours, 7 or 30 or 90 days, a year, or everything retained). The finest tier that still reaches back that far draws the chart, so a day shows hourly bars and a year shows daily ones.
- A stacked chart shows one series per name over time, with a top-N table (totals and share) underneath.
- Charts are plain SVG drawn in the browser. No CDN, no build step, so they work fully offline.
- Reads come from memory, so the page always includes data newer than the last flush. It refreshes periodically; stats are not pushed over the WebSocket.

```
GET /admin/stats?by=key&metric=total_tokens&from=<ts>&to=<ts>   time series, one series per name
                                                                (optional &bucket=1d to force a tier)
GET /admin/stats/raw                                            the stats.json contents
```

---
