// App shell: navigation, theme, live system status, routes.
import { h, $, api, mount, route, dispatch, state, ensureMeta, sleep } from "./lib.js";
import { icon } from "./ui.js";
import { desk } from "./pages/desk.js";
import { analyse } from "./pages/analyse.js";
import { investigate } from "./pages/investigate.js";
import { factors } from "./pages/factors.js";
import { monitor } from "./pages/monitor.js";
import { prioritise } from "./pages/prioritise.js";
import { data } from "./pages/data.js";
import { cases } from "./pages/cases.js";
import { evidence } from "./pages/evidence.js";
import { statusPage } from "./pages/status.js";

const NAV = [
  ["Work", [["desk", "Desk", "/"], ["analyse", "Analyse a report", "/analyse"], ["investigate", "Assistant", "/investigate"], ["factors", "Factor graph", "/factors"]]],
  ["Monitor", [["monitor", "Monitor", "/monitor"], ["prioritise", "Prioritise", "/prioritise"]]],
  ["Your material", [["data", "Your data", "/data"], ["cases", "Saved cases", "/cases"]]],
  ["Reference", [["evidence", "Evidence and method", "/evidence"], ["status", "System status", "/status"]]],
];

function buildRail() {
  const rail = $("#rail");
  const theme = h("button", { class: "btn ghost sm", id: "theme", onclick: toggleTheme, "aria-label": "Switch between light and dark" }, themeLabel());
  mount(rail,
    h("div", { class: "brand" },
      h("svg", { width: 30, height: 30, viewBox: "0 0 32 32", "aria-hidden": "true" }, h("rect", { width: 32, height: 32, rx: 4, fill: "var(--blue)" }),
        [6, 11, 18, 23].map(x => h("rect", { x, y: 8, width: 3, height: 16, fill: "#fff" }))),
      h("div", {}, h("b", {}, "AHIS"), h("span", {}, "Aviation hazard workbench"))),
    h("nav", { class: "nav" }, NAV.map(([group, items]) => h("div", {}, h("div", { class: "nav-h" }, group),
      items.map(([id, label, href]) => h("a", { href: "#" + href, "data-nav": id }, icon(id), label))))),
    h("div", { class: "rail-foot" }, h("div", { id: "sysline", class: "row", style: { marginBottom: "8px" } }, h("span", { class: "dot load" }), "Starting…"), theme));
  $("#menu").onclick = () => rail.classList.toggle("open");
  rail.addEventListener("click", e => { if (e.target.closest("a")) rail.classList.remove("open"); });
}
const themeLabel = () => ((document.documentElement.getAttribute("data-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark" ? "Light theme" : "Dark theme");
function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  try { localStorage.setItem("ahis_theme", next); } catch { /* private mode: the choice just will not persist */ }
  $("#theme").textContent = themeLabel();
}

function markNav(id) { document.querySelectorAll(".nav a").forEach(a => { if (a.dataset.nav === id) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); }); }

let lastStatus = null;
export async function pollStatus() {
  for (;;) {
    try {
      const s = await api.get("/status"); lastStatus = s; window.__status = s;
      const bad = Object.values(s.parts).filter(p => p.state === "missing" || p.state === "error").length;
      const el = $("#sysline");
      if (el) mount(el, h("a", { href: "#/status", style: { color: "inherit", display: "flex", alignItems: "center" } },
        h("span", { class: "dot " + (s.loading ? "load" : bad ? "warn" : "ok") }), s.loading ? `Starting… ${s.ready}/${s.total}` : bad ? `${bad} part${bad > 1 ? "s" : ""} unavailable` : "All parts ready"));
      document.dispatchEvent(new CustomEvent("ahis-status", { detail: s }));
      if (!s.loading) { await sleep(20000); continue; }
    } catch { const el = $("#sysline"); if (el) mount(el, h("span", { class: "dot bad" }), "Not reachable"); }
    await sleep(1500);
  }
}

async function boot() {
  buildRail();
  state.root = $("#app"); state.onroute = markNav;
  route("/", desk, "desk"); route("/analyse", analyse, "analyse"); route("/analyse/:id", analyse, "analyse");
  route("/investigate", investigate, "investigate"); route("/investigate/:id", investigate, "investigate");
  route("/factors", factors, "factors"); route("/factors/:source/:target", factors, "factors");
  route("/monitor", monitor, "monitor"); route("/monitor/:region/:category", monitor, "monitor");
  route("/prioritise", prioritise, "prioritise"); route("/prioritise/:id", prioritise, "prioritise");
  route("/data", data, "data"); route("/data/:id", data, "data");
  route("/cases", cases, "cases"); route("/evidence", evidence, "evidence"); route("/evidence/:tab", evidence, "evidence"); route("/evidence/:tab/:doc", evidence, "evidence");
  route("/status", statusPage, "status");
  pollStatus();
  try { await ensureMeta(); } catch { /* pages ask again when they need it */ }
  dispatch();
}
boot();
