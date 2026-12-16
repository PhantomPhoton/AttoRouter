# Capabilities

A model group's members don't always do the same things: one box runs a vision model, another a text-only one, a third cannot call tools. AttoRouter keeps track of four capabilities per member, `tools`, `vision`, `thinking` and `audio`, and uses them to **place** requests and to **report** what a model can do.

- **Where they come from.** `capabilities: [tools, vision]` on a member (or on the group, as the default for members that don't say) is authoritative: those, and nothing else. Without it they are read from the upstream where it says:
  - **Ollama**: `POST /api/show` for each model (`tools`, `vision`, `thinking`);
  - **Anthropic**: `GET /v1/models/{id}` (image input and thinking; tool use is assumed);
  - **llama.cpp / Unsloth** (`context: auto`): `GET /props`, which reports `modalities` (vision, audio) and, in newer builds, whether the chat template supports tools. It describes the one model the server runs, so it is only applied while the server isn't known to host several.

  They are read at start, after a reload, every five minutes and when an upstream recovers; a failed read keeps what was learnt. Anything not reported is **unknown**, and unknown is never held against a member.
- **Placement.** A request that offers `tools` needs tools; one with an image (an `image_url`, `image` or `input_image` part, or Ollama's `images`) needs vision; an `input_audio` part needs audio. Thinking is never required. A member **known to lack** something the request needs is not eligible (so the tier falls through exactly as for an unhealthy member), and among the free members those **known to have** it are preferred over ones that merely might, whatever the router's `select`. If every member is known to lack it the request is refused straight away with `400 unsupported_capability`.
- **Reporting.** `GET /v1/models` (and `/v1/models/{id}`) lists `capabilities`, the **superset**: everything at least one member is known to do, which is honest because the request is steered to a member that has it. `capabilities_guaranteed` is what *every* member can do, so what works whichever one is picked. Neither is sent when nothing is known. Ollama's `POST /api/show` returns the superset after `completion` / `embedding`, plus `capabilities_guaranteed`; the Anthropic shape carries `capabilities.image_input.supported` and `capabilities.thinking.supported` (true if any member can, false if none can, absent if unknown).
- **Visible:** `GET /admin/models` lists each member's known capabilities, and the routing dry-run takes `"require": ["vision"]` and says why a member is skipped.

