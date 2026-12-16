"use strict";
// Everything is rendered with textContent (never innerHTML).

const $ = (id) => document.getElementById(id);
function el(tag, attrs = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (v === true) node.setAttribute(k, "");
    else if (v !== false && v != null) node.setAttribute(k, v);
  }
  for (const kid of kids) node.append(kid);
  return node;
}
const pill = (status) => el("span", { class: `pill s-${status}` }, status);

async function api(path, options = {}) {
  const init = { method: options.method || "GET", headers: {} };
  if (options.body !== undefined) {
    init.body = JSON.stringify(options.body);
    init.headers["content-type"] = "application/json";
  }
  const response = await fetch(path, init);
  let data = null;
  try { data = await response.json(); } catch { /* not JSON */ }
  return { ok: response.ok, status: response.status, data };
}

function message(box, kind, text, lines = []) {
  const node = el("div", { class: `msgbox ${kind}` }, text);
  for (const line of lines) node.append(el("div", {}, "• " + line));
  box.replaceChildren(node);
}
function failure(box, result) {
  const d = result.data || {};
  message(box, "problem", d.error || `HTTP ${result.status}`, d.problems || (d.hint ? [d.hint] : []));
}

let status = { config: { files: {}, allow_config_edit: false, directory: null } };
const canEdit = (section) => Boolean(status.config.files[section]);

// ------------------------------------------------------------------- tabs
const loaders = { models: loadModels, routers: loadRouters, dryrun: loadDryRun, upstreams: loadUpstreams, keys: loadKeys, sessions: loadSessions, config: loadConfig };
let current = "models";
function show(tab) {
  current = tab;
  for (const b of document.querySelectorAll("#tabs button")) b.classList.toggle("active", b.dataset.tab === tab);
  for (const p of document.querySelectorAll(".panel")) p.classList.toggle("active", p.id === tab);
  loaders[tab]();
}
for (const b of document.querySelectorAll("#tabs button")) b.addEventListener("click", () => show(b.dataset.tab));

function editNote(box, ...sections) {
  const off = sections.filter((x) => !canEdit(x));
  if (!off.length) { box.replaceChildren(); return; }
  const names = off.map((x) => `${x}.yaml`).join(" and ");
  const why = !status.config.allow_config_edit
    ? `Editing is off. Set admin.allow_config_edit in admin.yaml to true (everything but admin.yaml) or to a list such as [upstreams, keys] to enable it.`
    : `${names} cannot be edited here: it is not in admin.allow_config_edit, or the file is not writable.`;
  message(box, "warning", why);
}

// ------------------------------------------------- upstream / router / model entries
const TEMPLATES = {
  upstreams: "type: openai          # openai | ollama | anthropic\nbase_url: \"http://host:8080/v1\"\nmax_concurrent: 1\n",
  routers: "tiers:\n  - upstreams: [ upstream-name ]\n",
  models: "router: router-name\nmembers:\n  - { upstream: upstream-name, model: upstream-model-name }\n",
};
const SINGULAR = { upstreams: "upstream", routers: "router", models: "model group", keys: "key" };
let entry = null;  // { section, name } while editing, name === null when creating

function entryButtons(section, name) {
  const can = canEdit(section);
  const edit = el("button", { class: "small", disabled: !can }, "Edit");
  edit.addEventListener("click", (e) => { e.stopPropagation(); openEntry(section, name); });
  const del = el("button", { class: "small", disabled: !can }, "Delete");
  del.addEventListener("click", (e) => { e.stopPropagation(); deleteEntry(section, name); });
  return [edit, del];
}
const entryActions = (section, name) => el("td", { class: "actions" }, ...entryButtons(section, name));

let formSpecs = null;
async function getFormSpecs() {
  if (!formSpecs) {
    const r = await api("/admin/forms");
    if (r.ok) formSpecs = r.data;
  }
  return formSpecs;
}

// What the reference dropdowns offer: the upstreams and routers that exist right now.
async function referenceNames() {
  const [up, models] = await Promise.all([api("/admin/upstreams"), api("/admin/models")]);
  const asked = {}; // one question per upstream per dialog
  return {
    groups: ((models.data && models.data.models) || []).map((m) => m.name),
    upstreams: (up.data || []).map((u) => u.name),
    routers: Object.keys((models.data && models.data.routers) || {}),
    models: (name) => asked[name] ??= api(`/admin/upstreams/${encodeURIComponent(name)}/models`).then((r) =>
      r.ok ? { models: r.data.models } : { error: (r.data && r.data.error) || `HTTP ${r.status}` }),
  };
}

// Show the entry as a form or as YAML. Returns false (after telling the user) if it can't be loaded.
async function showEntryAs(mode) {
  const { section, name } = entry;
  let saved = { data: {}, text: TEMPLATES[section] };
  if (section === "keys") {
    saved = { data: name === null ? {} : keyData(keyList.find((k) => k.name === name)) };
  } else if (name !== null) {
    const r = await api(`/admin/entries/${section}/${encodeURIComponent(name)}`);
    if (!r.ok) { alert((r.data && r.data.error) || `HTTP ${r.status}`); return false; }
    saved = r.data;
  }
  if (mode === "form") {
    const specs = await getFormSpecs();
    if (!specs) { alert("could not load the form definitions"); return false; }
    entry.form = buildGroup(specs[section], saved.data || {}, await referenceNames());
    $("entry-form").replaceChildren(entry.form.node);
  } else {
    entry.form = null;
    $("entry-text").value = saved.text;
  }
  entry.mode = mode;
  $("entry-form").hidden = mode !== "form";
  $("entry-text").hidden = mode !== "yaml";
  $("entry-mode").textContent = mode === "form" ? "Edit as YAML" : "Back to the form";
  $("entry-mode").hidden = section === "keys"; // a key's secret never leaves the server: form only
  $("entry-help").hidden = mode !== "form";
  $("entry-help").textContent = section === "keys" && name === null
    ? "The key is shown once, after you save. Only its SHA-256 hash is written to keys.yaml. Blank means the default."
    : "Only the settings you change are written; comments and anything else in the file are kept. Blank means the default.";
  $("entry-result").replaceChildren();
  return true;
}

async function openEntry(section, name) {
  entry = { section, name, mode: "form", form: null };
  $("entry-title").textContent = name === null ? `New ${SINGULAR[section]}` : `Edit ${SINGULAR[section]} ${name}`;
  $("entry-name-row").style.display = name === null ? "" : "none";
  $("entry-name").value = "";
  $("entry-prefix-row").style.display = section === "keys" && name === null ? "" : "none";
  $("entry-prefix").value = status.config.key_prefix || "";
  if (!(await showEntryAs("form"))) return;
  $("entry-dialog").showModal();
}

$("entry-mode").addEventListener("click", async () => {
  if (!confirm("Switching discards what you have changed in this dialog so far. Continue?")) return;
  await showEntryAs(entry.mode === "form" ? "yaml" : "form");
});
async function deleteEntry(section, name) {
  const last = section === "keys" && keyList.length === 1
    ? "\n\nIt is the last key: with no keys, authentication is turned off." : "";
  if (!confirm(`Delete ${SINGULAR[section]} ${name}? It is removed from its config file (a backup is kept).${last}`)) return;
  const r = await api(section === "keys" ? `/admin/keys/${encodeURIComponent(name)}` : `/admin/entries/${section}/${encodeURIComponent(name)}`,
    { method: "DELETE" });
  if (!r.ok) { alert([(r.data && r.data.error) || `HTTP ${r.status}`, ...((r.data && r.data.problems) || [])].join("\n")); return; }
  showSaved(r.data);
  loaders[current]();
}
function showSaved(data) {
  const notes = [];
  if (data.needs_restart && data.needs_restart.length) notes.push("needs a restart: " + data.needs_restart.join(", "));
  notes.push(...(data.warnings || []));
  if (notes.length) alert("Saved and applied.\n\n" + notes.join("\n"));
}
$("entry-cancel").addEventListener("click", () => $("entry-dialog").close());
$("entry-save").addEventListener("click", async () => {
  const { section, name } = entry;
  if (section === "keys") return saveKey(name);
  const content = entry.mode === "form" ? { data: entry.form.collect() } : { text: $("entry-text").value };
  const result = name === null
    ? await api(`/admin/entries/${section}`, { method: "POST", body: { name: $("entry-name").value.trim(), ...content } })
    : await api(`/admin/entries/${section}/${encodeURIComponent(name)}`, { method: "PUT", body: content });
  if (!result.ok) return failure($("entry-result"), result);
  $("entry-dialog").close();
  showSaved(result.data);
  loaders[current]();
});
$("model-new").addEventListener("click", () => openEntry("models", null));
$("router-new").addEventListener("click", () => openEntry("routers", null));
$("upstream-new").addEventListener("click", () => openEntry("upstreams", null));
$("key-new").addEventListener("click", () => openEntry("keys", null));

// -------------------------------------------------------------- upstreams
async function loadUpstreams() {
  editNote($("upstreams-note"), "upstreams");
  $("upstream-new").disabled = !canEdit("upstreams");
  const { data } = await api("/admin/upstreams");
  const rows = $("upstream-rows");
  rows.replaceChildren();
  for (const u of data) {
    rows.append(el("tr", {}, el("td", {}, u.name), el("td", {}, u.protocol), el("td", {}, pill(u.state)),
      el("td", { class: "num" }, `${u.in_flight}/${u.max_concurrent}`),
      el("td", {}, u.context ? String(u.context) : ""), entryActions("upstreams", u.name)));
  }
}

// ----------------------------------------------------------------- models
async function loadModels() {
  editNote($("models-note"), "models");
  $("model-new").disabled = !canEdit("models");
  const { data } = await api("/admin/models");
  const rows = $("model-rows");
  rows.replaceChildren();
  for (const m of data.models) {
    const members = el("td", {});
    for (const x of m.members) {
      members.append(el("div", {}, pill(x.state), " ", `${x.upstream} / ${x.model}`,
        x.context ? el("span", { class: "muted" }, ` (context ${x.context})`) : ""));
    }
    rows.append(el("tr", {}, el("td", {}, m.name), el("td", {}, m.router),
      el("td", {}, m.kind ? m.kind.join(", ") : ""), members, entryActions("models", m.name)));
  }
}

async function loadRouters() {
  editNote($("routers-note"), "routers");
  $("router-new").disabled = !canEdit("routers");
  const [{ data }, ups] = await Promise.all([api("/admin/models"), api("/admin/upstreams")]);
  const states = Object.fromEntries((ups.data || []).map((u) => [u.name, u.state]));
  const rows = $("router-rows");
  rows.replaceChildren();
  const setting = (label, value) => [el("dt", {}, label), el("dd", {}, value)];
  const onOff = (on) => el("span", { class: on ? "" : "muted" }, on ? "on" : "off");
  for (const [name, r] of Object.entries(data.routers)) {
    const tiers = el("td", { class: "detail" });
    r.tiers.forEach((t, i) => {
      const note = [`pick ${t.select.replace("_", " ")}`];
      if (t.fall_through.includes("busy")) note.push(`next tier if all busy${t.busy_wait ? ` for ${t.busy_wait}s` : ""}`);
      tiers.append(el("div", { class: "tierline" },
        el("b", { class: "tiernum" }, String(i + 1)),
        ...t.upstreams.map((u) => el("span", { class: `pill s-${states[u] || "off"}`, title: states[u] || "unknown" }, u)),
        el("span", { class: "muted" }, note.join(" · "))));
    });
    const settings = el("td", {}, el("dl", { class: "kv" },
      ...setting("queue", `${r.queue.max_wait ? r.queue.max_wait + "s" : "no limit"}, up to ${r.queue.max_depth}`),
      ...setting("retries", String(r.retry.attempts)),
      ...setting("affinity", onOff(r.session_affinity.enabled)),
      ...setting("prompt cache", onOff(r.prompt_cache.enabled)),
      ...setting("context check", onOff(r.context_check.enabled))));
    const users = data.models.filter((m) => m.router === name).map((m) => m.name);
    rows.append(el("tr", {}, el("td", {}, el("b", {}, name)), tiers, settings,
      el("td", { class: users.length ? "detail" : "detail muted" }, users.length ? users.join(", ") : "no model group"),
      entryActions("routers", name)));
  }
  if (!Object.keys(data.routers).length) {
    rows.append(el("tr", {}, el("td", { colspan: 5, class: "empty" }, "No routers yet. A model group needs one.")));
  }
}

async function loadDryRun() {
  const [models, keys] = await Promise.all([api("/admin/models"), api("/admin/keys")]);
  const select = $("dr-model");
  const chosen = select.value;
  select.replaceChildren(...((models.data && models.data.models) || []).map((m) => el("option", { value: m.name }, m.name)));
  if (chosen) select.value = chosen;
  const ks = $("dr-key");
  const kept = ks.value;
  ks.replaceChildren(el("option", { value: "" }, "(any)"), ...(keys.data || []).map((k) => el("option", { value: k.name }, k.name)));
  ks.value = kept;
}

$("dr-run").addEventListener("click", async () => {
  const body = { model: $("dr-model").value };
  if ($("dr-key").value) body.key = $("dr-key").value;
  if ($("dr-prompt").value !== "") body.prompt_tokens = Number($("dr-prompt").value);
  if ($("dr-output").value !== "") body.output_tokens = Number($("dr-output").value);
  const needs = $("dr-require").value.split(/[\s,]+/).filter(Boolean);
  if (needs.length) body.require = needs;
  const result = await api("/admin/route/dry-run", { method: "POST", body });
  const box = $("dr-result");
  if (!result.ok) return failure(box, result);
  const r = result.data;
  box.replaceChildren(el("div", { class: "msgbox good" }, r.outcome));
  for (const n of r.notes) box.append(el("div", { class: "msgbox warning" }, n));
  for (const t of r.tiers) {
    const tier = el("div", { class: "tier" }, el("h4", {}, `Tier ${t.tier} (select ${t.select})`));
    for (const m of t.members) {
      tier.append(el("div", {}, pill(m.state), ` ${m.upstream} / ${m.model}  `,
        el("span", { class: "muted" }, `${m.in_flight}/${m.max_concurrent} slots: ${m.verdict}${m.loaded ? " (model loaded)" : ""}`)));
    }
    if (t.result) tier.append(el("div", { class: "muted" }, "→ " + t.result));
    box.append(tier);
  }
});

// ------------------------------------------------------------------- keys
let keyList = [];
const onOff = (on) => el("span", { class: `pill ${on ? "s-ok" : "s-off"}` }, on ? "on" : "off");
async function loadKeys() {
  editNote($("keys-note"), "keys");
  $("key-new").disabled = !canEdit("keys");
  const { data } = await api("/admin/keys");
  keyList = data;
  const rows = $("key-rows");
  rows.replaceChildren();
  const can = canEdit("keys");
  for (const k of data) {
    const [edit, del] = entryButtons("keys", k.name);
    const rotate = el("button", { class: "small", disabled: !can || k.storage === "reference",
      title: k.storage === "reference" ? "this key comes from an env var or file" : "" }, "Rotate");
    rotate.addEventListener("click", async (e) => {
      e.stopPropagation();
      if (!confirm(`Rotate key ${k.name}? The old key stops working immediately.`)) return;
      const r = await api(`/admin/keys/${encodeURIComponent(k.name)}/rotate`, { method: "POST" });
      r.ok ? showSecret(r.data) : failure($("new-secret"), r);
      loadKeys();
    });
    rows.append(el("tr", {}, el("td", {}, k.name), el("td", { class: "num" }, String(k.priority)),
      el("td", {}, k.models ? k.models.join(", ") : "all"), el("td", { class: "num" }, k.max_concurrent ?? ""),
      el("td", {}, limitsText(k.rate_limit)),
      el("td", {}, onOff(k.capture_bodies)), el("td", {}, onOff(k.enabled)), el("td", {}, k.storage),
      el("td", { class: "num" }, String(k.in_flight)), el("td", { class: "actions" }, edit, rotate, del)));
  }
}
function limitsText(limits) {
  if (!limits) return "none";
  const short = { requests_per_minute: "req/min", tokens_per_minute: "tok/min", tokens_per_day: "tok/day" };
  return Object.entries(limits).map(([name, v]) => `${short[name]} ${v.used}/${v.limit}`).join(", ");
}
function showSecret(k) {
  $("new-secret").replaceChildren(el("div", { class: "msgbox good" },
    `Key ${k.name} (copy it now; it cannot be shown again): `, el("code", { class: "secret" }, k.key)));
}
// A key as the form shows it: what is set, with the limits as plain numbers.
function keyData(k) {
  const data = { priority: k.priority, capture_bodies: k.capture_bodies, enabled: k.enabled };
  if (k.models) data.models = k.models;
  if (k.max_concurrent != null) data.max_concurrent = k.max_concurrent;
  if (k.rate_limit) {
    data.rate_limit = {};
    for (const [name, v] of Object.entries(k.rate_limit)) data.rate_limit[name] = v.limit;
  }
  return data;
}
async function saveKey(name) {
  const changes = entry.form.collect();
  let result;
  if (name === null) {
    const body = { name: $("entry-name").value.trim(), ...changes };
    if ($("entry-prefix").value !== status.config.key_prefix) body.prefix = $("entry-prefix").value;
    if (body.rate_limit && !Object.keys(body.rate_limit).length) delete body.rate_limit;
    result = await api("/admin/keys", { method: "POST", body });
  } else {
    // a limits box emptied completely removes the setting
    if (changes.rate_limit && !Object.keys(changes.rate_limit).length) changes.rate_limit = null;
    result = await api(`/admin/keys/${encodeURIComponent(name)}`, { method: "PATCH", body: changes });
  }
  if (!result.ok) return failure($("entry-result"), result);
  $("entry-dialog").close();
  $("new-secret").replaceChildren();
  if (name === null) showSecret(result.data);
  loadKeys();
}

// --------------------------------------------------------------- sessions
async function loadSessions() {
  const { data } = await api("/admin/sessions");
  const rows = $("session-rows");
  rows.replaceChildren();
  for (const s of data) rows.append(el("tr", {}, el("td", {}, s.router), el("td", {}, s.model),
    el("td", {}, el("code", {}, s.session)), el("td", {}, s.upstream),
    el("td", { class: "num" }, `${s.idle_s}s`), el("td", { class: "num" }, `${s.expires_in_s}s`)));
  $("session-empty").style.display = data.length ? "none" : "block";
}
setInterval(() => { if (current === "sessions") loadSessions(); }, 5000);

// --------------------------------------------------------------- settings
// server, admin, stats, adapters and response_pins: one tab and one form each, like the other files.
const SETTINGS_FILES = ["server", "admin", "stats", "adapters", "response_pins"];
const settings = {}; // file -> { note, form, result, save, path, built }

for (const file of SETTINGS_FILES) {
  const panel = {
    note: el("div"), form: el("div", { class: "settings-form" }), result: el("div"),
    save: el("button", { class: "primary" }, "Save and apply"), path: el("span", { class: "muted" }), built: null,
  };
  settings[file] = panel;
  panel.save.addEventListener("click", () => saveSettings(file));
  document.querySelector("main").append(el("section", { id: file, class: "panel" },
    panel.note, panel.form, panel.result, el("div", { class: "toolbar" }, panel.save, panel.path),
    el("p", { class: "muted" }, "Only the settings you change are written; comments and anything else in the file are kept, and a blank setting goes back to its default. "
      + "Listener settings (addresses, ports, the state directory) need a restart, which is done outside this page.")));
  loaders[file] = () => showSettings(file);
}

async function showSettings(file, result) {
  const panel = settings[file];
  editNote(panel.note, file);
  const [specs, r] = await Promise.all([getFormSpecs(), api(`/admin/config/${file}`)]);
  if (!specs) return message(panel.result, "problem", "could not load the form definitions");
  if (!r.ok) return failure(panel.result, r);
  panel.built = buildGroup(specs[file], r.data.data || {}, {});
  panel.form.replaceChildren(el("fieldset", { class: "plain", disabled: !r.data.editable }, panel.built.node));
  panel.save.disabled = !r.data.editable;
  panel.path.textContent = r.data.path;
  if (result) result();
  else if (r.data.problems.length) message(panel.result, "problem", "The running config is the last good one; the files on disk have problems:", r.data.problems);
  else panel.result.replaceChildren();
}

async function saveSettings(file) {
  const panel = settings[file];
  const r = await api(`/admin/config/${file}`, { method: "PUT", body: { data: panel.built.collect() } });
  if (!r.ok) return failure(panel.result, r);
  const lines = [];
  if (r.data.applied.length) lines.push("applied live: " + r.data.applied.join(", "));
  if (r.data.needs_restart.length) lines.push("needs a restart: " + r.data.needs_restart.join(", "));
  if (r.data.backup) lines.push("previous version saved as " + r.data.backup);
  await showSettings(file, () => message(panel.result,
    r.data.needs_restart.length || r.data.warnings.length ? "warning" : "good", "Saved and applied.", [...lines, ...r.data.warnings]));
}

// ----------------------------------------------------------------- config
let etag = null;
let fileList = [];
async function loadConfig() {
  const list = await api("/admin/config");
  if (!list.ok) return failure($("c-result"), list);
  fileList = list.data.files;
  const select = $("c-file");
  const chosen = select.value || "upstreams";
  select.replaceChildren(...fileList.map((f) => el("option", { value: f.section },
    f.name + (f.exists ? "" : " (not created yet)") + (f.editable ? "" : "  [read-only]"))));
  select.value = chosen;
  await loadFile();
}
async function loadFile() {
  const section = $("c-file").value;
  editNote($("config-note"), section);
  const r = await api(`/admin/config/${section}`);
  if (!r.ok) return failure($("c-result"), r);
  etag = r.data.etag;
  $("c-text").value = r.data.text;
  $("c-text").readOnly = !r.data.editable;
  $("c-path").textContent = r.data.path + (r.data.masked ? "  (literal secrets are masked)" : "");
  $("c-save").disabled = !r.data.editable;
  if (r.data.problems.length) message($("c-result"), "problem", "The running config is the last good one; the files on disk have problems:", r.data.problems);
  else $("c-result").replaceChildren();
}
$("c-file").addEventListener("change", loadFile);
$("c-reload").addEventListener("click", loadFile);
$("c-validate").addEventListener("click", async () => {
  const response = await fetch(`/admin/config/${$("c-file").value}/validate`, { method: "POST", body: $("c-text").value });
  const data = await response.json();
  if (!response.ok && !data.problems) return failure($("c-result"), { status: response.status, data });
  data.ok ? message($("c-result"), data.warnings.length ? "warning" : "good", "The config is valid.", data.warnings)
          : message($("c-result"), "problem", "The config has problems:", data.problems);
});
$("c-save").addEventListener("click", async () => {
  const r = await api(`/admin/config/${$("c-file").value}`, { method: "PUT", body: { text: $("c-text").value, etag } });
  if (!r.ok) return failure($("c-result"), r);
  etag = r.data.etag;
  const lines = [];
  if (r.data.applied.length) lines.push("applied live: " + r.data.applied.join(", "));
  if (r.data.needs_restart.length) lines.push("needs a restart: " + r.data.needs_restart.join(", "));
  if (r.data.backup) lines.push("previous version saved as " + r.data.backup);
  message($("c-result"), r.data.needs_restart.length || r.data.warnings.length ? "warning" : "good",
    "Saved and applied.", [...lines, ...r.data.warnings]);
});

// ------------------------------------------------------------------- init
(async () => {
  const r = await api("/admin/state");
  if (r.ok) status = r.data;
  show("models");
})();
