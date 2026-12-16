# Scope

AttoRouter is deliberately small. It is not:

- A billing or spend-tracking system: no dollars, budgets, invoices, teams/orgs or SSO.
- A user or role system: the admin listener has no authentication of its own.
- A cluster: state is in memory in a single process; there is no HA or multi-node coordination.
- A model server: it never loads models itself.
- A translator for every provider's native API: upstreams are OpenAI-compatible servers, Ollama, or Anthropic. A gateway that speaks to other providers can sit behind it as an OpenAI-compatible upstream.

---
