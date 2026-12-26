"use strict";
// All data is rendered with textContent (never innerHTML), so request text can't inject markup.

const MAX_ROWS = 50;
const requests = new Map();   // id -> metadata
const bodies = new Map();     // id -> {request, text, tools, reasoning, end, missed}  (page memory only)
const upstreams = new Map();
let selected = null;
let canEdit = false;
let socket = null;
let retry = 500;
let liveTick = null;  // interval while any request is in flight: keep queued/duration live

const $ = (id) => document.getElementById(id);
function el(tag, attrs = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v; else node.setAttribute(k, v);
  }
  for (const kid of kids) node.append(kid);
  return node;
}
const fmtMs = (v) => (v == null ? "" : v < 1000 ? `${Math.round(v)} ms` : `${(v / 1000).toFixed(1)} s`);
const fmtTime = (ts) => new Date(ts * 1000).toLocaleTimeString();
const pill = (status) => el("span", { class: `pill s-${status}` }, status);

function renderUpstreams() {
  const box = $("upstreams");
  box.replaceChildren();
  for (const u of upstreams.values()) {
    const pct = Math.min(100, (u.in_flight / u.max_concurrent) * 100);
    const bar = el("div", { class: "bar" }, el("span", { style: `width:${pct}%` }));
    const card = el("div", { class: "card" },
      el("div", { class: "name" }, el("span", {}, u.name, " ", el("span", { class: "type" }, u.protocol)), pill(u.state)),
      el("div", { class: "row" }, el("span", {}, `slots ${u.in_flight}/${u.max_concurrent}`), el("span", {}, `queued for: ${u.queued_for ?? 0}`)),
      bar);
    // each loaded model with max input + total ctx (a window belongs to a model, not the server);
    // when the server omits max input we show the calculated total − reserved value
    const fmtCtx = (input, total, calculated) => {
      if (input == null && total == null) return "";
      const inPart = input != null ? `${input.toLocaleString()} in` + (calculated ? " (calc)" : "") : null;
      const totPart = total != null ? `${total.toLocaleString()} max ctx` : null;
      return [inPart, totPart].filter(Boolean).join(" · ");
    };
    const loaded = u.loaded_models || [];
    if (loaded.length) {
      card.append(el("div", { class: "muted" }, loaded.length > 1 ? "loaded models" : "loaded model"));
      for (const m of loaded) {
        const label = fmtCtx(m.max_input, m.total ?? m.context, m.max_input_calculated);
        card.append(el("div", { class: "loadedmodel" }, m.model, label ? el("div", { class: "muted" }, label) : ""));
      }
    }
    if (u.context && !loaded.some((m) => m.total ?? m.context)) {
      card.append(el("div", { class: "muted" }, fmtCtx(u.max_input, u.context, u.max_input_calculated)));
    }
    if (u.last_error && u.state !== "healthy") card.append(el("div", { class: "err" }, u.last_error));
    if (canEdit) {
      const paused = u.paused;
      const button = el("button", {}, paused ? "Resume" : "Pause");
      button.addEventListener("click", async () => {
        button.disabled = true;
        const r = await fetch(`/admin/upstreams/${encodeURIComponent(u.name)}/${paused ? "resume" : "pause"}`, { method: "POST" });
        if (!r.ok) alert((await r.json()).error || `HTTP ${r.status}`);
      });
      card.append(button);
    }
    box.append(card);
  }
}

// The status column is the request's status text; its state sets the colour (completed green, problems stand out).
function statusText(r) {
  return ["completed", "failed", "cancelled", "queued"].includes(r.state)
    ? el("span", { class: `s-${r.state}` }, r.status)
    : r.status;
}

// How the client called us (chat, messages, ...), then what the request needs and whether it streams.
function endpointCell(r) {
  const tags = [...(r.needs || []), ...(r.stream ? ["stream"] : [])];
  return el("span", {}, r.endpoint, tags.length ? el("span", { class: "muted" }, ` ${tags.join(" ")}`) : "");
}

const DONE = new Set(["completed", "failed", "cancelled"]);

function queuedMs(r) {
  if (r.queued_ms != null) return r.queued_ms;
  if (r.state !== "queued") return null;
  const since = r.queued_since ?? r.ts;
  return Math.max(0, Date.now() - since * 1000);
}

function durationMs(r) {
  if (r.duration_ms != null) return r.duration_ms;
  if (DONE.has(r.state)) return null;
  return Math.max(0, Date.now() - r.ts * 1000);
}

function ttftMs(r) {
  if (r.ttft_ms != null) return r.ttft_ms;
  // only streams have a first token; tick from when we sent until it arrives
  if (!r.stream || r.sent_since == null || DONE.has(r.state)) return null;
  return Math.max(0, Date.now() - r.sent_since * 1000);
}

function tokensPerS(r) {
  if (DONE.has(r.state) || r.duration_ms != null) return r.tokens_per_s;
  if (!r.stream || r.generating_since == null || !r.completion_tokens) return r.tokens_per_s;
  const generating = Math.max(0, Date.now() - r.generating_since * 1000) / 1000;
  if (generating <= 0) return null;
  return Math.round((r.completion_tokens / generating) * 10) / 10;
}

function rateLabel(r) {
  const rate = tokensPerS(r);
  if (rate == null) return "";
  return (r.estimated && !DONE.has(r.state) ? "~" : "") + rate;
}

function needsLiveTick() {
  return [...requests.values()].some((r) =>
    (r.state === "queued" && r.queued_ms == null)
    || (r.duration_ms == null && !DONE.has(r.state))
    || (r.stream && r.ttft_ms == null && r.sent_since != null && !DONE.has(r.state))
    || (r.stream && r.generating_since != null && !DONE.has(r.state)));
}

function syncLiveTick() {
  if (needsLiveTick() && liveTick === null) liveTick = setInterval(tickLive, 250);
  if (!needsLiveTick() && liveTick !== null) { clearInterval(liveTick); liveTick = null; }
}

function tickLive() {
  const now = Date.now();
  for (const cell of document.querySelectorAll("#requests td[data-live]")) {
    const r = requests.get(cell.parentNode.dataset.id);
    if (!r) continue;
    if (cell.classList.contains("queued")) {
      if (r.state !== "queued" || r.queued_ms != null) continue;
      cell.textContent = fmtMs(Math.max(0, now - (r.queued_since ?? r.ts) * 1000));
    } else if (cell.classList.contains("duration")) {
      if (r.duration_ms != null || DONE.has(r.state)) continue;
      cell.textContent = fmtMs(Math.max(0, now - r.ts * 1000));
    } else if (cell.classList.contains("ttft")) {
      if (r.ttft_ms != null || !r.stream || r.sent_since == null || DONE.has(r.state)) continue;
      cell.textContent = fmtMs(Math.max(0, now - r.sent_since * 1000));
    } else if (cell.classList.contains("rate")) {
      if (!r.stream || r.generating_since == null || DONE.has(r.state)) continue;
      cell.textContent = rateLabel(r);
    }
  }
  syncLiveTick();
}

function renderRequests() {
  const body = $("requests");
  const activeOnly = $("filter").value === "active";
  const rows = [...requests.values()]
    .filter((r) => !activeOnly || !DONE.has(r.state))
    .sort((a, b) => (DONE.has(a.state) - DONE.has(b.state)) || (b.ts - a.ts))
    .slice(0, MAX_ROWS);
  body.replaceChildren();
  for (const r of rows) {
    const upstream = r.upstream || "";
    const tokens = r.estimated ? "~" : "";
    const wait = queuedMs(r);
    const queued = el("td", { class: "num queued" }, fmtMs(wait));
    if (r.state === "queued" && r.queued_ms == null) queued.dataset.live = "";
    const lasting = el("td", { class: "num duration" }, fmtMs(durationMs(r)));
    if (r.duration_ms == null && !DONE.has(r.state)) lasting.dataset.live = "";
    const ttft = el("td", { class: "num ttft" }, fmtMs(ttftMs(r)));
    if (r.stream && r.ttft_ms == null && r.sent_since != null && !DONE.has(r.state)) ttft.dataset.live = "";
    const rate = el("td", { class: "num rate" }, rateLabel(r));
    if (r.stream && r.generating_since != null && !DONE.has(r.state)) rate.dataset.live = "";
    const tr = el("tr", { class: r.id === selected ? "selected" : "", "data-id": r.id },
      el("td", {}, fmtTime(r.ts)), el("td", {}, r.key), el("td", {}, r.model), el("td", {}, endpointCell(r)),
      el("td", { class: "detail" }, statusText(r)), el("td", {}, upstream),
      queued, ttft,
      el("td", { class: "num" }, r.prompt_tokens == null ? "" : tokens + r.prompt_tokens),
      el("td", { class: "num" }, r.cached_tokens ?? ""),
      el("td", { class: "num" }, r.completion_tokens == null ? "" : tokens + r.completion_tokens),
      rate, lasting,
      el("td", { class: "cap" }, bodies.has(r.id) ? el("span", { title: "prompt and response are available: click to view" }, "●") : ""));
    tr.addEventListener("click", () => { selected = r.id; renderDetail(); renderRequests(); });
    body.append(tr);
  }
  $("empty").style.display = rows.length ? "none" : "block";
  $("count").textContent = `${requests.size} tracked`;
  syncLiveTick();
}

// ---------------------------------------------------- JSON in captured text
// JSON anywhere in captured text (a whole message, a ```json fence, or a string inside other JSON, such as
// a tool call's arguments) is shown as a tree whose nodes fold. What the reader folded is remembered across
// re-renders (a streaming reply redraws the dialog), keyed by request and place.
const folded = new Set();

function parseJson(text) {
  const t = text.trim();
  if (!/^[{[]/.test(t) || !/[}\]]$/.test(t)) return undefined;
  try { const v = JSON.parse(t); return v !== null && typeof v === "object" ? v : undefined; } catch { return undefined; }
}

function jsonScalar(value) {
  if (typeof value === "string" && value.includes("\n")) return el("pre", { class: "j-text" }, value);
  const cls = typeof value === "string" ? "j-str" : value === null ? "j-null" : `j-${typeof value}`;
  return el("span", { class: cls }, JSON.stringify(value));
}

// One row: `label: value`. Objects and arrays (and strings that hold them) become foldable nodes.
function jsonRow(label, value, scope, path, depth) {
  const prefix = label === null ? [] : [el("span", { class: "j-key" }, `${label}: `)];
  if (typeof value === "string" && depth < 8) {
    const inner = parseJson(value);
    if (inner !== undefined) { value = inner; prefix.push(el("span", { class: "j-note" }, "(JSON string) ")); }
  }
  if (value === null || typeof value !== "object") return el("div", { class: "jrow" }, ...prefix, jsonScalar(value));
  const entries = Array.isArray(value) ? value.map((v, i) => [i, v]) : Object.entries(value);
  const [open, close] = Array.isArray(value) ? ["[", "]"] : ["{", "}"];
  if (!entries.length) return el("div", { class: "jrow" }, ...prefix, `${open}${close}`);
  const key = `${scope}|${path}`;
  const node = el("details", { class: "jnode" },
    el("summary", {}, ...prefix, open,
      el("span", { class: "j-count" }, ` ${entries.length} ${Array.isArray(value) ? "item" : "key"}${entries.length === 1 ? "" : "s"} `), close));
  node.open = !folded.has(key); // (before the listener: setting it is not the reader folding it)
  node.addEventListener("toggle", () => { if (node.open) folded.delete(key); else folded.add(key); });
  const kids = el("div", { class: "jchildren" });
  for (const [k, v] of entries) kids.append(jsonRow(Array.isArray(value) ? null : k, v, scope, `${path}.${k}`, depth + 1));
  node.append(kids);
  return node;
}

function jsonTree(value, scope) {
  return el("div", { class: "jtree" }, jsonRow(null, value, scope, "$", 0));
}

// Text, with any JSON in it as trees: all of it, or each ```json fence. Plain text is left as it was.
function renderText(text, scope) {
  const whole = parseJson(text);
  if (whole !== undefined) return jsonTree(whole, scope);
  const wrap = el("div");
  let last = 0, found = 0;
  for (const m of text.matchAll(/```(?:json)?[ \t]*\n([\s\S]*?)\n```/g)) {
    const inner = parseJson(m[1]);
    if (inner === undefined) continue;
    if (m.index > last) wrap.append(el("pre", { class: "text" }, text.slice(last, m.index)));
    wrap.append(jsonTree(inner, `${scope}.${found++}`));
    last = m.index + m[0].length;
  }
  if (!found) return el("pre", { class: "text" }, text);
  if (last < text.length) wrap.append(el("pre", { class: "text" }, text.slice(last)));
  return wrap;
}

function renderMessages(request, id) {
  const wrap = el("div");
  const messages = Array.isArray(request.messages) ? request.messages : [];
  if (request.prompt !== undefined) wrap.append(typeof request.prompt === "string" ? renderText(request.prompt, `${id}|prompt`) : jsonTree(request.prompt, `${id}|prompt`));
  messages.forEach((m, i) => {
    let text = m.content;
    if (Array.isArray(text)) text = text.map((p) => (p.type === "text" ? p.text : `[${p.type}${p.image_url ? ": " + p.image_url.url : ""}]`)).join("\n");
    else if (text == null) text = "";
    const parts = text === "" && m.tool_calls ? [] : [renderText(text, `${id}|msg${i}`)];
    if (m.tool_calls) parts.push(jsonTree(m.tool_calls, `${id}|msg${i}.calls`));
    wrap.append(el("div", { class: "msg" }, el("b", {}, m.role), ...parts));
  });
  if (request.input !== undefined) wrap.append(typeof request.input === "string" ? renderText(request.input, `${id}|input`) : jsonTree(request.input, `${id}|input`));
  return wrap;
}

// The dialog keeps one container per section and only rebuilds a section whose content changed, so a
// streaming reply redraws just the reply: the prompt (often large) and any fold the reader is clicking
// stay put. Redraws are also batched, so a fast stream costs a few per second rather than one per token.
let view = null;
let detailTimer = null;
let placementTimer = null;

function detailView(r) {
  if (view && view.id === r.id) return view;
  const kv = el("dl", { class: "kv" });
  const close = el("button", { class: "small", title: "Close (Esc)" }, "Close");
  close.addEventListener("click", () => $("detail").close());
  const box = el("div", { class: "detailpane" }, el("h3", {}, "Request ", r.id, close), kv);
  const placement = el("section", { class: "placement-section" },
    el("h3", {}, "Placement"),
    el("table", { class: "placement" },
      el("thead", {}, el("tr", {}, el("th", {}, "Placement requirement"), el("th", {}, "Eligible upstreams"))),
      el("tbody")));
  box.append(placement);
  const sections = {};
  for (const [name, title] of [["prompt", "Prompt"], ["response", "Response"], ["reasoning", "Reasoning"], ["tools", "Tool calls"]]) {
    const head = el("h3", {}, title), body = el("div");
    sections[name] = { head, body, sig: null };
    box.append(head, body);
  }
  const notes = el("div");
  box.append(notes);
  view = { id: r.id, box, kv, placement, sections, notes };
  return view;
}

// `sig` says whether the content changed since last time; null hides the section.
function fillSection(v, name, sig, build) {
  const s = v.sections[name];
  s.head.hidden = s.body.hidden = sig === null;
  if (sig === null) { s.sig = null; return; }
  if (s.sig === sig) return;
  s.sig = sig;
  s.body.replaceChildren(build());
}

function renderDetailSoon() {
  if (detailTimer === null) detailTimer = setTimeout(renderDetail, 150);
}

function renderDetail() {
  clearTimeout(detailTimer);
  detailTimer = null;
  clearTimeout(placementTimer);
  placementTimer = null;
  const pane = $("detail");
  const r = requests.get(selected);
  if (!r) { if (pane.open) pane.close(); return; }
  const v = detailView(r);
  if (v.box.parentNode !== pane) pane.replaceChildren(v.box);
  const kv = el("dl", { class: "kv" });
  const add = (k, val) => { if (val != null && val !== "") kv.append(el("dt", {}, k), el("dd", {}, String(val))); };
  add("id", r.id); add("key", r.key); add("model group", r.model); add("router", r.router);
  add("priority", r.priority); add("endpoint", r.endpoint ? `${r.endpoint}${r.api ? ` (${r.api} API)` : ""}` : "");
  add("needs", (r.needs || []).join(", ")); add("streaming", r.stream ? "yes" : "");
  add("upstream", r.upstream); add("upstream model", r.upstream_model);
  add("upstream protocol", r.upstream_type ? `${r.upstream_type}${r.api && r.api !== r.upstream_type ? `, translated from ${r.api}` : ""}` : "");
  add("attempts", r.attempts); add("finish reason", r.finish_reason);
  add("tokens", r.prompt_tokens == null ? "" : `${r.prompt_tokens} in, ${r.completion_tokens} out${r.estimated ? " (estimated)" : ""}`);
  add("cached tokens", r.cached_tokens); add("error", r.error);
  v.kv.replaceChildren(...kv.children);
  const placement = (r.placement || []).filter((item) =>
    item.expires_at == null || item.expires_at > Date.now() / 1000);
  const placementBody = el("tbody");
  for (const item of placement) {
    placementBody.append(el("tr", {},
      el("td", {}, item.requirement),
      el("td", {}, (item.providers || []).join(", ") || "none")));
  }
  if (!placement.length) placementBody.append(el("tr", {},
    el("td", { colspan: "2", class: "muted" }, "No placement requirements.")));
  v.placement.querySelector("tbody").replaceWith(placementBody);
  const nextExpiry = placement.reduce(
    (soonest, item) => item.expires_at == null ? soonest : Math.min(soonest, item.expires_at),
    Infinity,
  );
  if (Number.isFinite(nextExpiry)) {
    placementTimer = setTimeout(renderDetail, Math.max(0, nextExpiry * 1000 - Date.now()));
  }
  const b = r.has_body ? bodies.get(r.id) : null;
  fillSection(v, "prompt", b ? 1 : null, () => renderMessages(b.request || {}, r.id));
  fillSection(v, "response", b ? `${b.text.length}:${b.end ? 1 : 0}` : null,
    () => (b.text ? renderText(b.text, `${r.id}|response`) : el("pre", { class: "text" }, b.end ? "(no text)" : "…")));
  fillSection(v, "reasoning", b && b.reasoning ? b.reasoning.length : null, () => renderText(b.reasoning, `${r.id}|reasoning`));
  fillSection(v, "tools", b && b.tools.length ? b.tools.length : null, () => jsonTree(b.tools, `${r.id}|tools`));
  const notes = [];
  if (!r.has_body) notes.push("Prompt and response text is only shown for keys with capture_bodies enabled.");
  else if (!b) notes.push("Body capture is on for this key, but this request started before the page connected, so its text wasn't sent.");
  else if (b.missed) notes.push("Missed some text: this browser could not keep up.");
  v.notes.replaceChildren(...notes.map((text) => el("p", { class: "note" }, text)));
  if (!pane.open) {
    if (typeof pane.showModal === "function") pane.showModal();
    else pane.setAttribute("open", "");
  }
}

// Closing it (the button, Esc, or a click on the backdrop) deselects the request.
$("detail").addEventListener("close", () => {
  // A close event may arrive after a new row was opened. In that case it belongs to
  // the old dialog state and must not clear the new selection.
  if ($("detail").open) return;
  selected = null;
  view = null;
  clearTimeout(placementTimer);
  placementTimer = null;
  renderRequests();
});
$("detail").addEventListener("click", (e) => {
  const box = $("detail").getBoundingClientRect(); // the backdrop is part of the dialog's own click target
  const inside = e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom;
  if (e.target === $("detail") && !inside) $("detail").close();
});

function bodyFor(id) {
  if (!bodies.has(id)) {
    bodies.set(id, { request: null, text: "", tools: [], reasoning: "", end: null, missed: false });
    queueMicrotask(renderRequests); // the row gets its dot once there is something to view
  }
  return bodies.get(id);
}

function trimRequests() {
  if (requests.size <= MAX_ROWS) return;
  const oldest = [...requests.values()].sort((a, b) => a.ts - b.ts);
  for (const r of oldest.slice(0, requests.size - MAX_ROWS)) {
    requests.delete(r.id);
    bodies.delete(r.id);
  }
}

function handle(event) {
  switch (event.type) {
    case "snapshot":
      upstreams.clear(); requests.clear(); bodies.clear();
      for (const u of event.upstreams) upstreams.set(u.name, u);
      for (const r of event.requests) requests.set(r.id, r);
      trimRequests();
      renderUpstreams(); renderRequests(); renderDetail();
      break;
    case "request.update": {
      const { type, ...meta } = event;
      requests.set(meta.id, meta);
      trimRequests();
      renderRequests();
      if (selected !== null && !requests.has(selected)) renderDetail();
      else if (meta.id === selected) renderDetailSoon();
      break;
    }
    case "upstream.update": {
      const { type, ...u } = event;
      upstreams.set(u.name, u);
      renderUpstreams();
      break;
    }
    case "request.body":
      if (requests.has(event.id)) {
        bodyFor(event.id).request = event.request;
        if (event.id === selected) renderDetailSoon();
      }
      break;
    case "request.delta": {
      if (!requests.has(event.id)) break;
      const b = bodyFor(event.id);
      if (event.text) b.text += event.text;
      if (event.reasoning) b.reasoning += event.reasoning;
      if (event.tool_calls) b.tools.push(event.tool_calls);
      if (event.id === selected) renderDetailSoon();
      break;
    }
    case "request.end":
      if (requests.has(event.id)) {
        bodyFor(event.id).end = event;
        if (event.id === selected) renderDetailSoon();
      }
      break;
    case "bodies.missed": for (const b of bodies.values()) if (!b.end) b.missed = true; renderDetailSoon(); break;
    case "config.reloaded":
      showBanner(event.ok ? "" : `Config reload rejected (the previous config is still running): ${event.error}`);
      loadStatus();
      break;
    default: break;
  }
}

function showBanner(text) {
  const banner = $("banner");
  banner.textContent = text;
  banner.hidden = !text;
}

async function loadStatus() {
  try {
    const state = await (await fetch("/admin/state")).json();
    canEdit = Boolean(state.config.files.upstreams);
    showBanner(state.reload_problems.length ? `Config reload rejected (the previous config is still running): ${state.reload_problems.join("; ")}` : "");
    renderUpstreams();
  } catch { /* the websocket status already tells the user */ }
}

function connect() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${scheme}://${location.host}/admin/ws`);
  socket.addEventListener("open", () => {
    retry = 500;
    $("conn").textContent = "live"; $("conn").classList.add("up");
  });
  socket.addEventListener("message", (m) => handle(JSON.parse(m.data)));
  socket.addEventListener("close", () => {
    $("conn").textContent = "disconnected, retrying"; $("conn").classList.remove("up");
    setTimeout(connect, retry); retry = Math.min(retry * 2, 8000);
  });
}

$("filter").addEventListener("change", renderRequests);
loadStatus();
connect();
