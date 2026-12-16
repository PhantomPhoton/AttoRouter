# Model-loaded awareness

Ollama unloads idle models and loading one into VRAM takes seconds, so with several Ollama boxes it pays to send a request where its model is already resident. AttoRouter polls `GET /api/ps` on every `type: ollama` upstream (`loaded_poll`, default `5s`, `0` turns it off) and, **when a tier would otherwise pick among several free members**, narrows the choice to those that have the model loaded.

- It is a tiebreak only, like affinity. It never overrides tier order, never skips a free slot for a busy loaded member, and does nothing under `select: first` (that is an explicit preference order).
- A session pin wins over it; it decides only what affinity and the select policy leave open.
- A request that is routed to an Ollama member marks that model as loaded immediately, so a burst does not scatter across boxes while waiting for the next poll.
- The snapshot is a few seconds stale at worst. A failed poll means *unknown* and prefers nothing; `:latest` is ignored when comparing names.
- Loaded models appear on the monitor's upstream cards, and the routing dry-run says when the tiebreak decided.

