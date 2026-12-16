"use strict";
const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const PALETTE = ["#2563eb", "#16a34a", "#d97706", "#9333ea", "#dc2626", "#0891b2", "#be185d", "#65a30d", "#7c3aed", "#475569"];

function svg(tag, attrs = {}, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text != null) node.textContent = text;
  return node;
}
const human = (n) => (n >= 1e9 ? (n / 1e9).toFixed(1) + "B" : n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? (n / 1e3).toFixed(1) + "k" : String(Math.round(n)));

function labelFor(t, bucket) {
  const d = new Date(t * 1000);
  return bucket >= 86400 ? d.toLocaleDateString([], { month: "short", day: "numeric" })
    : d.toLocaleString([], { month: "short", day: "numeric", hour: "numeric" });
}

function draw(data) {
  const names = Object.keys(data.series).sort((a, b) => data.totals[b] - data.totals[a]);
  const colour = new Map(names.map((n, i) => [n, PALETTE[i % PALETTE.length]]));
  const W = 1000, H = 320, L = 52, R = 10, T = 10, B = 34;
  const n = data.times.length;
  const stacks = data.times.map((_, i) => names.reduce((s, name) => s + data.series[name][i], 0));
  const max = Math.max(1, ...stacks);
  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img" });
  for (let g = 0; g <= 4; g++) {
    const y = T + (H - T - B) * (1 - g / 4);
    chart.append(svg("line", { x1: L, x2: W - R, y1: y, y2: y, stroke: "currentColor", "stroke-opacity": 0.12 }));
    chart.append(svg("text", { x: L - 6, y: y + 4, "text-anchor": "end" }, human((max * g) / 4)));
  }
  const bw = (W - L - R) / Math.max(n, 1);
  data.times.forEach((t, i) => {
    let y = H - B;
    for (const name of names) {
      const v = data.series[name][i];
      if (!v) continue;
      const h = (v / max) * (H - T - B);
      y -= h;
      const rect = svg("rect", { x: L + i * bw + bw * 0.08, y, width: Math.max(bw * 0.84, 1), height: h, fill: colour.get(name) });
      rect.append(svg("title", {}, `${name}: ${v.toLocaleString()} (${labelFor(t, data.bucket_seconds)})`));
      chart.append(rect);
    }
  });
  const ticks = Math.min(8, n);
  for (let k = 0; k < ticks; k++) {
    const i = Math.round((k * (n - 1)) / Math.max(ticks - 1, 1));
    const anchor = k === 0 ? "start" : k === ticks - 1 ? "end" : "middle";
    chart.append(svg("text", { x: L + i * bw + bw / 2, y: H - 10, "text-anchor": anchor }, labelFor(data.times[i], data.bucket_seconds)));
  }
  $("chart").replaceChildren(chart);

  const legend = $("legend"); legend.replaceChildren();
  for (const name of names.slice(0, 20)) {
    const sw = document.createElement("i"); sw.style.background = colour.get(name);
    const item = document.createElement("span"); item.append(sw, name); legend.append(item);
  }
  const total = names.reduce((s, name) => s + data.totals[name], 0);
  const body = $("totals"); body.replaceChildren();
  for (const name of names) {
    const tr = document.createElement("tr");
    for (const [text, cls] of [[name, ""], [data.totals[name].toLocaleString(), "num"], [total ? ((100 * data.totals[name]) / total).toFixed(1) + "%" : "", "num"]]) {
      const td = document.createElement("td"); td.textContent = text; if (cls) td.className = cls; tr.append(td);
    }
    body.append(tr);
  }
  $("empty").style.display = names.length ? "none" : "block";
  $("persist").textContent = data.persistent ? "saved to stats.json" : "memory only (set server.state_dir to keep history)";
  $("persist").classList.toggle("up", data.persistent);
}

async function load() {
  const range = Number($("range").value);
  const params = new URLSearchParams({ by: $("by").value, metric: $("metric").value });
  if (range) params.set("from", String(Date.now() / 1000 - range));
  const response = await fetch(`/admin/stats?${params}`);
  if (!response.ok) { $("empty").textContent = (await response.json()).error; $("empty").style.display = "block"; return; }
  draw(await response.json());
}
for (const id of ["by", "metric", "range"]) $(id).addEventListener("change", load);
load();
setInterval(load, 15000);
