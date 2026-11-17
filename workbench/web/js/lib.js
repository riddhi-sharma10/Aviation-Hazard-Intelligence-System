// Small shared toolkit: element builder, API client, formatting, overlays, router. No framework, no build step.

export const SVGNS = "http://www.w3.org/2000/svg";

export function h(tag, props, ...kids) {
  const svg = ["svg", "g", "path", "line", "rect", "circle", "text", "polyline", "polygon", "defs", "pattern", "title", "tspan"].includes(tag);
  const el = svg ? document.createElementNS(SVGNS, tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.setAttribute("class", v);
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k === "html") el.innerHTML = v;
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === "value" && !svg) el.value = v;
    else if (k === "checked" || k === "selected" || k === "disabled" || k === "hidden") { if (v) el.setAttribute(k, ""); }
    else el.setAttribute(k, v === true ? "" : v);
  }
  add(el, kids);
  return el;
}
function add(el, kids) {
  for (const k of kids.flat(Infinity)) {
    if (k === null || k === undefined || k === false) continue;
    el.append(k instanceof Node ? k : document.createTextNode(String(k)));
  }
}
export const $ = (s, r = document) => r.querySelector(s);
export const $$ = (s, r = document) => [...r.querySelectorAll(s)];
export function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); return el; }
export function mount(el, ...kids) { clear(el); add(el, kids); return el; }

// ---- API -------------------------------------------------------------------------------------------------------------
export class ApiError extends Error { constructor(msg, status, part) { super(msg); this.status = status; this.part = part; } }
async function call(method, path, body, params) {
  let url = "/api" + path;
  if (params) {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== null && v !== "") q.set(k, v);
    const s = q.toString(); if (s) url += "?" + s;
  }
  let res;
  try {
    res = await fetch(url, { method, headers: body ? { "Content-Type": "application/json" } : undefined, body: body ? JSON.stringify(body) : undefined });
  } catch { throw new ApiError("Cannot reach the workbench. Is it still running?", 0); }
  const ct = res.headers.get("content-type") || "";
  const data = ct.includes("json") ? await res.json() : await res.text();
  if (!res.ok) {
    let msg = (data && data.detail) || res.statusText;
    if (Array.isArray(msg)) msg = msg.map(m => m.msg).join("; ");
    throw new ApiError(String(msg), res.status, data && data.part);
  }
  return data;
}
export const api = {
  get: (p, params) => call("GET", p, null, params), post: (p, b) => call("POST", p, b || {}), patch: (p, b) => call("PATCH", p, b || {}), del: p => call("DELETE", p),
};

// ---- formatting ------------------------------------------------------------------------------------------------------
const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
export const monthLabel = m => (m && /^\d{4}-\d{2}$/.test(m)) ? `${MON[+m.slice(5) - 1]} ${m.slice(0, 4)}` : (m || "");
export const pct = (x, d = 0) => x === null || x === undefined ? "–" : (100 * x).toFixed(d) + "%";
export const num = (x, d = 0) => x === null || x === undefined || Number.isNaN(x) ? "–" : Number(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
export const signed = (x, d = 4) => x === null || x === undefined ? "–" : (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);
export const titleCase = s => (s || "").replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
export const axisName = a => ({ anomaly: "Anomaly", contributing_factor: "Contributing factor", primary_problem: "Primary problem", human_factor: "Human factor", hazard: "Hazard category" }[a] || titleCase(a));
export const debounce = (fn, ms = 250) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
export const nodeLabel = id => (id || "").includes(":") ? id.split(":").slice(1).join(":") : id;
export function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

// shared lookups filled by main.js from /api/meta
export const meta = { categories: {}, regions: [], axes: {}, months: {}, loaded: false };
export const catName = id => meta.categories[id] || titleCase(id);
// the lookups need the monitor and report store to be up; ask again until they are, so a page opened during start-up still gets its menus
export async function ensureMeta() {
  if (meta.loaded && meta.regions.length) return meta;
  for (let i = 0; i < 30; i++) {
    const m = await api.get("/meta");
    Object.assign(meta, { axes: m.axes, regions: m.regions, categories: Object.fromEntries(m.categories.map(c => [c.id, c.name])), months: m.months, suggestions: m.suggestions, reader: m.reader, n: m.n_reports });
    if (m.regions.length) { meta.loaded = true; return meta; }
    await sleep(1500);
  }
  return meta;
}

// ---- overlays --------------------------------------------------------------------------------------------------------
let toastBox;
export function toast(msg, bad = false) {
  toastBox = toastBox || document.body.appendChild(h("div", { class: "toasts", role: "status" }));
  const t = h("div", { class: "toast" + (bad ? " bad" : "") }, msg);
  toastBox.append(t);
  setTimeout(() => t.remove(), bad ? 7000 : 3200);
}
let drawerEl, backEl;
export function openDrawer(title, bodyFn, opts = {}) {
  closeDrawer(true);
  backEl = h("div", { class: "drawer-back", onclick: () => closeDrawer() });
  const body = h("div", { class: "drawer-body" }, h("div", { class: "loading" }, h("span", { class: "spin" }), "Loading…"));
  const titleEl = h("div", { class: "grow" }, h("div", { class: "tiny muted" }, opts.kicker || ""), h("h3", {}, title));
  drawerEl = h("aside", { class: "drawer", role: "dialog", "aria-label": title }, h("div", { class: "drawer-head" }, titleEl,
    h("button", { class: "btn ghost sm", onclick: () => closeDrawer(), "aria-label": "Close" }, "Close")), body);
  document.body.append(backEl, drawerEl);
  requestAnimationFrame(() => { backEl.classList.add("on"); drawerEl.classList.add("on"); });
  Promise.resolve(bodyFn(body, titleEl)).catch(e => mount(body, h("div", { class: "note bad" }, e.message || String(e))));
}
export function closeDrawer(instant) {
  if (!drawerEl) return;
  const d = drawerEl, b = backEl; drawerEl = backEl = null;
  if (instant) { d.remove(); b.remove(); return; }
  d.classList.remove("on"); b.classList.remove("on"); setTimeout(() => { d.remove(); b.remove(); }, 180);
}
document.addEventListener("keydown", e => { if (e.key === "Escape") closeDrawer(); });
export function confirmBox(title, text, okLabel = "Delete") {
  return new Promise(res => {
    const done = v => { back.remove(); res(v); };
    const back = h("div", { class: "modal-back", onclick: e => { if (e.target === back) done(false); } },
      h("div", { class: "modal", role: "alertdialog", "aria-label": title }, h("h3", {}, title), h("p", { class: "muted", style: { margin: "8px 0 16px" } }, text),
        h("div", { class: "row", style: { justifyContent: "flex-end" } }, h("button", { class: "btn", onclick: () => done(false) }, "Cancel"),
          h("button", { class: "btn primary", onclick: () => done(true) }, okLabel))));
    document.body.append(back);
  });
}
export function promptBox(title, label, value = "", okLabel = "Save") {
  return new Promise(res => {
    const input = h("input", { class: "input", value, maxlength: 140 });
    const done = v => { back.remove(); res(v); };
    const back = h("div", { class: "modal-back", onclick: e => { if (e.target === back) done(null); } },
      h("form", { class: "modal", onsubmit: e => { e.preventDefault(); done(input.value.trim()); } }, h("h3", {}, title),
        h("div", { class: "field", style: { margin: "12px 0 16px" } }, h("label", {}, label), input),
        h("div", { class: "row", style: { justifyContent: "flex-end" } }, h("button", { type: "button", class: "btn", onclick: () => done(null) }, "Cancel"),
          h("button", { type: "submit", class: "btn primary" }, okLabel))));
    document.body.append(back); input.focus(); input.select();
  });
}

// tooltip for anything with data-tip
let tipEl;
document.addEventListener("mouseover", e => {
  const t = e.target.closest && e.target.closest("[data-tip]");
  if (!t) return;
  tipEl = tipEl || document.body.appendChild(h("div", { class: "tip", hidden: true }));
  tipEl.innerHTML = ""; tipEl.append(...t.getAttribute("data-tip").split("\n").map((l, i) => h("div", { style: i ? {} : { fontWeight: 600 } }, l)));
  tipEl.hidden = false; moveTip(e);
});
document.addEventListener("mousemove", e => { if (tipEl && !tipEl.hidden) moveTip(e); });
document.addEventListener("mouseout", e => { if (tipEl && e.target.closest && e.target.closest("[data-tip]")) tipEl.hidden = true; });
function moveTip(e) {
  const w = tipEl.offsetWidth, hh = tipEl.offsetHeight;
  tipEl.style.left = Math.min(e.clientX + 14, innerWidth - w - 8) + "px"; tipEl.style.top = (e.clientY + 16 + hh > innerHeight ? e.clientY - hh - 12 : e.clientY + 16) + "px";
}

// ---- router ----------------------------------------------------------------------------------------------------------
const routes = [];
let cleanup = null;
export function route(pattern, fn, nav) { routes.push({ parts: pattern.split("/").filter(Boolean), fn, nav }); }
export function navigate(path) { if (location.hash === "#" + path) dispatch(); else location.hash = path; }
export function currentNav() { return state.nav; }
export const state = { nav: "", root: null, onroute: null };
export async function dispatch() {
  const segs = (location.hash || "#/").slice(1).split("?")[0].split("/").filter(Boolean).map(decodeURIComponent);   // split first: labels contain "/"
  for (const r of routes) {
    const params = {}; let ok = r.parts.length === segs.length || (r.parts.at(-1) === "*" && segs.length >= r.parts.length - 1);
    if (!ok) continue;
    r.parts.forEach((p, i) => { if (!ok) return; if (p.startsWith(":")) params[p.slice(1)] = segs[i]; else if (p === "*") params.rest = segs.slice(i).join("/"); else if (p !== segs[i]) ok = false; });
    if (!ok) continue;
    if (cleanup) { try { cleanup(); } catch { /* page cleanup must never block navigation */ } cleanup = null; }
    state.nav = r.nav || ""; state.onroute && state.onroute(state.nav);
    clear(state.root); window.scrollTo(0, 0);
    try { cleanup = (await r.fn(state.root, params)) || null; }
    catch (e) { showError(state.root, e); }
    return;
  }
  navigate("/");
}
export function showError(root, e, retry) {
  const loading = e.status === 503;
  mount(root, h("div", { class: "empty" }, h("b", {}, loading ? "This part is still starting" : "Something went wrong"), e.message || String(e),
    h("div", { style: { marginTop: "14px" } }, h("button", { class: "btn", onclick: () => (retry ? retry() : dispatch()) }, "Try again"),
      " ", h("a", { class: "btn ghost", href: "#/status" }, "System status"))));
  if (loading) setTimeout(() => { if (document.contains(root) && root.querySelector(".empty")) (retry ? retry() : dispatch()); }, 3500);
}
window.addEventListener("hashchange", dispatch);

// retry a load while a part of the system is still starting (503), then give up with a clear message
export async function whenReady(fn, tries = 40) {
  for (let i = 0; ; i++) {
    try { return await fn(); }
    catch (e) { if (e.status !== 503 || i >= tries) throw e; await sleep(2000); }
  }
}
export function pageHead(title, lede, ...actions) {
  return h("header", { class: "page-head" }, h("div", { class: "grow" }, h("h1", {}, title), lede ? h("p", { class: "lede" }, lede) : null),
    actions.length ? h("div", { class: "actions" }, ...actions) : null);
}
export function copy(text) { navigator.clipboard?.writeText(text).then(() => toast("Copied"), () => toast("Could not copy", true)); }
export function download(name, text, type = "text/plain") {
  const a = h("a", { href: URL.createObjectURL(new Blob([text], { type })), download: name }); document.body.append(a); a.click(); a.remove();
}
