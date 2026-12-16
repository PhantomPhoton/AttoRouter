"use strict";
// Renders the form specs from /admin/forms (see admin/forms.py) into DOM, and reads them back
// as the changes to make to one config entry. Everything is built with DOM calls, never innerHTML.
//
//   const form = buildGroup(spec, dataFromServer, { upstreams: [...], routers: [...] });
//   container.append(form.node);   ...   const changes = form.collect();
//
// collect() returns only what should be written: a field left at its default that was never in
// the file is left out, a field the user emptied is `null` (remove it from the file), and a field
// that isn't shown (it belongs to another upstream type) is left alone.

function h(tag, attrs = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (v === true) node.setAttribute(k, "");
    else if (v !== false && v != null) node.setAttribute(k, v);
  }
  for (const kid of kids) node.append(kid);
  return node;
}

const sameValue = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const asText = (v) => (Array.isArray(v) ? v.join(", ") : v == null ? "" : String(v));

// ---------------------------------------------------------------- one field's control
// Each returns { node, read }; read() gives the value, or undefined when the field is empty.

const controls = {
  text(f, v) {
    const input = h("input", { type: "text", placeholder: f.placeholder ?? asText(f.default), autocomplete: "off", spellcheck: "false" });
    input.value = asText(v);
    return { node: input, read: () => input.value.trim() || undefined };
  },
  int(f, v) {
    const input = h("input", { type: "number", min: f.min, placeholder: asText(f.default) });
    input.value = asText(v);
    return { node: input, read: () => (input.value === "" ? undefined : Number(input.value)) };
  },
  duration(f, v) {
    const input = h("input", { type: "text", placeholder: asText(f.default), size: "8", autocomplete: "off" });
    input.value = asText(v);
    return {
      node: input,
      read: () => {
        const text = input.value.trim();
        if (!text) return undefined;
        return /^0+(\.0+)?$/.test(text) ? 0 : text; // a bare zero is the one duration without a unit
      },
    };
  },
  percent(f, v) {
    return controls.text(f, v);
  },
  bool(f, v) {
    const input = h("input", { type: "checkbox" });
    input.checked = Boolean(v ?? f.default ?? false);
    return { node: input, read: () => input.checked };
  },
  select(f, v) {
    const input = h("select");
    const initial = v ?? f.default ?? "";
    if (initial === "") input.append(h("option", { value: "" }, "choose…"));
    for (const option of f.options) input.append(h("option", { value: option }, option));
    input.value = initial;
    return { node: input, read: () => input.value || undefined };
  },
  multi(f, v) {
    return checkboxes(f.options, v ?? f.default ?? []);
  },
  list(f, v) {
    const input = h("input", { type: "text", placeholder: asText(f.default), autocomplete: "off", spellcheck: "false", class: "wide" });
    input.value = asText(v);
    return {
      node: input,
      read: () => {
        const items = input.value.split(",").map((s) => s.trim()).filter(Boolean);
        return items.length ? items : undefined;
      },
    };
  },
  map(f, v) {
    const box = h("textarea", { rows: "3", spellcheck: "false", placeholder: "Name: value" });
    box.value = Object.entries(v || {}).map(([k, val]) => `${k}: ${val}`).join("\n");
    return {
      node: box,
      read: () => {
        const out = {};
        for (const line of box.value.split("\n")) {
          const at = line.indexOf(":");
          if (at > 0 && line.slice(at + 1).trim()) out[line.slice(0, at).trim()] = line.slice(at + 1).trim();
        }
        return Object.keys(out).length ? out : undefined;
      },
    };
  },
  context(f, v) {
    const input = h("input", { type: "text", placeholder: "tokens, or auto", size: "14", autocomplete: "off" });
    input.value = asText(v);
    return {
      node: input,
      read: () => {
        const text = input.value.trim();
        if (!text) return undefined;
        return /^\d+$/.test(text) ? Number(text) : text;
      },
    };
  },
  ref(f, v, ctx) {
    const names = ctx[f.of] || [];
    const input = h("select");
    if (!v || f.required) input.append(h("option", { value: "" }, "choose…"));
    for (const name of v && !names.includes(v) ? [...names, v] : names) input.append(h("option", { value: name }, name));
    input.value = v ?? "";
    return { node: input, read: () => input.value || undefined };
  },
  // A model name on the upstream picked in the sibling field `f.follows`: a dropdown of what that
  // upstream reports (ctx.models(name) -> { models } or { error }), with "other…" to type one
  // it doesn't list. Without a list it is just a text box.
  model(f, v, ctx) {
    const OTHER = "__other__";
    const select = h("select");
    const text = h("input", { type: "text", autocomplete: "off", spellcheck: "false", placeholder: "model name" });
    const note = h("div", { class: "fhelp" });
    const node = h("div", { class: "modelpick" }, select, text, note);
    text.value = asText(v);
    select.hidden = true;
    const current = () => (select.hidden || select.value === OTHER ? text.value.trim() : select.value) || undefined;
    const sync = () => { text.hidden = !select.hidden && select.value !== OTHER; };
    select.addEventListener("change", sync);
    const fill = (names, why) => {
      const keep = current() || "";
      note.textContent = why || "";
      if (!names || !names.length) {
        select.hidden = true;
        text.value = keep;
        if (names && !why) note.textContent = "That upstream lists no models: type the name.";
        return sync();
      }
      select.replaceChildren(h("option", { value: "" }, "(same as the group's name)"),
        ...names.map((n) => h("option", { value: n }, n)), h("option", { value: OTHER }, "other…"));
      select.hidden = false;
      if (!keep || names.includes(keep)) select.value = keep;
      else { select.value = OTHER; text.value = keep; }
      sync();
    };
    let asked;
    return {
      node,
      read: current,
      follow: (values) => {
        const upstream = values[f.follows];
        if (upstream === asked) return;
        asked = upstream;
        if (!upstream || !ctx.models) return fill(null);
        ctx.models(upstream).then((r) => { if (asked === upstream) fill(r.models, r.error); });
      },
    };
  },
  editfiles(f, v) {
    const mode = h("select");
    mode.append(
      h("option", { value: "no" }, "Nothing (read only)"),
      h("option", { value: "all" }, "Everything except admin.yaml"),
      h("option", { value: "some" }, "Only the files I tick"),
    );
    const files = checkboxes(f.options, Array.isArray(v) ? v : []);
    mode.value = Array.isArray(v) ? "some" : v === true ? "all" : "no";
    const node = h("div", {}, mode, files.node);
    const sync = () => { files.node.hidden = mode.value !== "some"; };
    mode.addEventListener("change", sync);
    sync();
    return {
      node,
      read: () => (mode.value === "all" ? true : mode.value === "some" ? files.read() || false : false),
    };
  },
  refs(f, v, ctx) {
    const have = v || [];
    const names = ctx[f.of] || [];
    return checkboxes([...names, ...have.filter((x) => !names.includes(x))], have, true);
  },
};

function checkboxes(options, chosen, keepOrder = false) {
  const box = h("div", { class: "checks" });
  const inputs = options.map((option) => {
    const input = h("input", { type: "checkbox", value: option });
    input.checked = chosen.includes(option);
    box.append(h("label", { class: "check" }, input, ` ${option}`));
    return input;
  });
  return {
    node: box,
    read: () => {
      const picked = inputs.filter((i) => i.checked).map((i) => i.value);
      if (keepOrder) picked.sort((a, b) => (chosen.indexOf(a) + 1 || 1e9) - (chosen.indexOf(b) + 1 || 1e9));
      return picked.length ? picked : undefined;
    },
  };
}

// ---------------------------------------------------------------- nested forms

function buildObject(f, value, ctx) {
  const group = buildGroup(f.fields, value || {}, ctx);
  const summary = h("summary", {}, f.label);
  if (f.help) summary.append(h("span", { class: "fsub" }, f.help)); // visible while collapsed
  const details = h("details", { class: "fobject" }, summary);
  details.open = value !== undefined; // set in the file: show it
  details.append(group.node);
  return { node: details, read: () => group.collect(), wide: true };
}

function normaliseItem(f, item) {
  if (typeof item === "string" && f.key === "members") { // "upstream" or "upstream/model"
    const [upstream, ...model] = item.split("/");
    return model.length ? { upstream, model: model.join("/") } : { upstream };
  }
  return item && typeof item === "object" ? item : {};
}

function buildRepeat(f, value, ctx) {
  const box = h("div", { class: "frepeat" });
  const list = h("div");
  const items = [];
  const renumber = () => items.forEach((item, i) => { item.title.textContent = `${f.label.replace(/s$/, "")} ${i + 1}`; });
  const add = (data) => {
    const group = buildGroup(f.fields, data, ctx);
    const title = h("strong");
    const up = h("button", { type: "button", class: "small", title: "move up" }, "↑");
    const down = h("button", { type: "button", class: "small", title: "move down" }, "↓");
    const remove = h("button", { type: "button", class: "small" }, "Remove");
    const node = h("div", { class: "fitem" }, h("div", { class: "fitem-head" }, title, up, down, remove), group.node);
    const item = { node, group, title };
    up.addEventListener("click", () => {
      const at = items.indexOf(item);
      if (at > 0) { items.splice(at - 1, 0, items.splice(at, 1)[0]); list.insertBefore(node, node.previousElementSibling); renumber(); }
    });
    down.addEventListener("click", () => {
      const at = items.indexOf(item);
      if (at < items.length - 1) { items.splice(at + 1, 0, items.splice(at, 1)[0]); list.insertBefore(node.nextElementSibling, node); renumber(); }
    });
    remove.addEventListener("click", () => { items.splice(items.indexOf(item), 1); node.remove(); renumber(); });
    items.push(item);
    list.append(node);
    renumber();
  };
  const start = value ?? f.default ?? []; // nothing in the file: show the default rows
  for (const item of start) add(normaliseItem(f, item));
  if (!start.length) add({});
  const addButton = h("button", { type: "button", class: "small" }, f.add || "Add");
  addButton.addEventListener("click", () => add({}));
  box.append(list, addButton);
  return { node: box, read: () => (items.length ? items.map((i) => i.group.collect()) : undefined) };
}

function buildField(f, value, ctx) {
  const row = h("div", { class: `frow ftype-${f.type}` });
  let built;
  if (f.type === "object") {
    built = buildObject(f, value, ctx);
    row.append(built.node);
  } else {
    built = f.type === "repeat" ? buildRepeat(f, value, ctx) : controls[f.type](f, value, ctx);
    const label = h("label", { class: "flabel" }, f.label, f.required ? h("span", { class: "req", title: "required" }, " *") : "");
    const body = h("div", { class: "fcontrol" }, built.node);
    if (f.help && f.type === "repeat") row.append(label, h("div", { class: "fhelp lead" }, f.help), body); // before the list it explains
    else {
      if (f.help) body.append(h("div", { class: "fhelp" }, f.help));
      row.append(label, body);
    }
  }
  return { row, read: built.read, follow: built.follow };
}

function buildGroup(fields, data, ctx) {
  const node = h("div", { class: "fgroup" });
  const rows = [];
  const advanced = h("details", { class: "advanced" }, h("summary", {}, "Advanced settings"));
  let advancedSet = false;
  for (const field of fields) {
    const built = buildField(field, data[field.key], ctx);
    rows.push({ field, ...built, shown: true });
    if (field.advanced) {
      advanced.append(built.row);
      if (field.key in data) advancedSet = true;
    } else {
      node.append(built.row);
    }
  }
  if (fields.some((f) => f.advanced)) {
    advanced.open = advancedSet;
    node.append(advanced);
  }

  const refresh = () => {
    const now = {};
    for (const r of rows) now[r.field.key] = r.read();
    for (const r of rows) {
      const when = r.field.when;
      r.shown = !when || Object.entries(when).every(([key, allowed]) => allowed.includes(now[key]));
      r.row.hidden = !r.shown;
    }
    for (const r of rows) if (r.follow) r.follow(now);
  };
  node.addEventListener("input", refresh);
  node.addEventListener("change", refresh);
  refresh();

  const collect = () => {
    refresh();
    const out = {};
    for (const r of rows) {
      if (!r.shown) continue; // not applicable right now: leave whatever the file has
      const key = r.field.key;
      const present = key in data;
      const value = r.read();
      if (r.field.type === "object") {
        if (Object.keys(value).length || present) out[key] = value;
      } else if (value === undefined) {
        if (present) out[key] = null; // the user emptied it: back to the default
      } else if (present || !("default" in r.field) || !sameValue(value, r.field.default)) {
        out[key] = value;
      }
    }
    return out;
  };
  return { node, collect };
}
