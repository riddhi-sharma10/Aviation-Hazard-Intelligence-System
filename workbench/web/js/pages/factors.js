import { h, api, mount, pageHead, pct, num, axisName, navigate, toast, whenReady, showError, nodeLabel, ensureMeta } from "../lib.js";
import { loadingBlock, acnLink, tabs, note, saveCase } from "../ui.js";
import { pathChain, neighbourMap } from "../charts.js";

export async function factors(root, params) {
  await ensureMeta().catch(() => {});
  let nodes = [];
  const body = h("div", {});
  mount(root, pageHead("Factor graph", "How the labels on ASRS reports go together. A link means two labels co-occur on enough reports; it shows association, not cause."), body);
  try { nodes = (await whenReady(() => api.get("/graph/nodes"))).nodes; } catch (e) { return showError(body, e); }
  const select = (id, value) => h("select", { class: "select", id, "aria-label": id }, h("option", { value: "" }, "Choose a label…"),
    ["contributing_factor", "human_factor", "anomaly", "hazard"].map(ax => h("optgroup", { label: axisName(ax) }, nodes.filter(n => n.axis === ax).map(n => h("option", { value: n.id, selected: n.id === value }, n.label)))));
  const src = select("From", params.source), dst = select("To", params.target);
  const pathOut = h("div", {}), mapOut = h("div", {}), centreSel = select("Label", params.source);

  async function findPath() {
    if (!src.value || !dst.value) { toast("Choose two labels.", true); return; }
    if (src.value === dst.value) { toast("Choose two different labels.", true); return; }
    history.replaceState(null, "", `#/factors/${encodeURIComponent(src.value)}/${encodeURIComponent(dst.value)}`);
    mount(pathOut, loadingBlock("Searching…"));
    try {
      const r = await api.get("/graph/path", { source: src.value, target: dst.value });
      if (!r.found) return mount(pathOut, h("div", { class: "empty" }, h("b", {}, "No association path"), r.message));
      const cmpBox = h("div", {});
      mount(pathOut, h("div", { class: "card" }, h("div", { class: "row wrap", style: { marginBottom: "8px" } }, h("h3", {}, `${r.nodes[0].label} to ${r.nodes.at(-1).label}`), h("span", { class: "chip" }, `${r.hops} step${r.hops > 1 ? "s" : ""}`),
        h("button", { class: "btn sm right", onclick: () => saveCase("note", `Path: ${r.nodes[0].label} to ${r.nodes.at(-1).label}`, { path: r }) }, "Save")),
        pathChain(r.nodes, r.edges),
        r.edges.map(e => h("div", { style: { marginTop: "14px" } }, h("div", { class: "row wrap" }, h("b", {}, `${e.from} → ${e.to}`), h("span", { class: "muted small" }, `${pct(e.cond_prob)} of the reports with ${e.from} also carry ${e.to} · ${num(e.n_acns)} reports`)),
          h("div", { class: "grid g2", style: { marginTop: "6px" } }, (e.reports || []).map(rp => h("div", { class: "ecard" }, h("div", { class: "row" }, acnLink(rp.acn), h("span", { class: "small muted" }, `${rp.month} ${rp.region || ""}`)), h("div", { class: "small", style: { color: "var(--ink-2)" } }, rp.snippet.slice(0, 200) + "…")))))),
        h("p", { class: "small muted", style: { marginTop: "12px" } }, r.note)),
        h("div", { class: "card", style: { marginTop: "14px" } }, h("div", { class: "row" }, h("h3", { class: "grow" }, "How the search ran"), h("button", { class: "btn sm", onclick: () => compare(cmpBox) }, "Compare BFS, Dijkstra and A*")), cmpBox));
    } catch (e) { mount(pathOut, h("div", { class: "note bad" }, e.message)); }
  }
  async function compare(box) {
    mount(box, loadingBlock("Running all four…"));
    try {
      const r = await api.get("/graph/compare", { source: src.value, target: dst.value });
      mount(box, h("div", { class: "tbox", style: { marginTop: "10px" } }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "Algorithm"), h("th", {}, "Path"), h("th", { class: "num" }, "Cost"), h("th", { class: "num" }, "Nodes expanded"), h("th", { class: "num" }, "Time (ms)"))),
        h("tbody", {}, r.runs.map(x => h("tr", {}, h("td", {}, x.algorithm), h("td", { class: "small" }, x.path.join(" → ")), h("td", { class: "num" }, x.cost === null ? "–" : x.cost.toFixed(3)), h("td", { class: "num" }, num(x.expanded)), h("td", { class: "num" }, x.milliseconds.toFixed(2))))))),
        h("p", { class: "small muted", style: { marginTop: "8px" } }, r.same_cost_for_cost_based_searches ? "Dijkstra and both A* searches agree on the cost; A* reaches it by expanding fewer nodes. " : "", r.note));
    } catch (e) { mount(box, h("div", { class: "note bad" }, e.message)); }
  }
  async function explore(id) {
    if (!id) return;
    centreSel.value = id; mount(mapOut, loadingBlock("Loading…"));
    try {
      const r = await api.get("/graph/subgraph", { centre: id, limit: 8 });
      const rows = r.edges.filter(e => e.source === r.centre.id).sort((a, b) => b.cond_prob - a.cond_prob);
      mount(mapOut, h("div", { class: "card" }, h("p", { class: "small muted", style: { margin: "0 0 6px" } }, "Line width shows the share of reports. Click a label to move to it."),
        neighbourMap(r.centre, r.nodes, r.edges, { onPick: explore })),
        h("div", { class: "tbox", style: { marginTop: "12px" } }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, `Often found together with ${r.centre.label}`), h("th", { class: "num" }, "Share of its reports"), h("th", { class: "num" }, "Reports"), h("th", {}, ""))),
          h("tbody", {}, rows.map(e => h("tr", {}, h("td", {}, e.to), h("td", { class: "num" }, pct(e.cond_prob)), h("td", { class: "num" }, num(e.n_acns)), h("td", {}, h("a", { href: `#/factors/${encodeURIComponent(e.source)}/${encodeURIComponent(e.target)}` }, "Path"))))))),
        h("p", { class: "small muted", style: { marginTop: "8px" } }, r.note));
    } catch (e) { mount(mapOut, h("div", { class: "note bad" }, e.message)); }
  }
  centreSel.addEventListener("change", () => explore(centreSel.value));
  const pathPane = h("div", {}, h("div", { class: "card" }, h("div", { class: "row wrap top" }, h("div", { class: "field grow" }, h("label", {}, "From"), src), h("div", { class: "field grow" }, h("label", {}, "To"), dst),
    h("div", { style: { alignSelf: "flex-end" } }, h("button", { class: "btn primary", onclick: findPath }, "Find the association path"))), h("p", { class: "small muted", style: { margin: "10px 0 0" } }, "Try Fatigue and Workload, or Staffing and Communication Breakdown.")), h("div", { style: { height: "14px" } }), pathOut);
  const explPane = h("div", {}, h("div", { class: "card" }, h("div", { class: "field", style: { maxWidth: "380px" } }, h("label", {}, "Label"), centreSel)), h("div", { style: { height: "14px" } }), mapOut);
  const show = t => mount(body, tabs([["path", "Path between two labels"], ["explore", "What goes with a label"]], t, show), t === "path" ? pathPane : explPane);
  show(params.source && !params.target ? "explore" : "path");
  if (params.source && params.target) findPath();
  else if (params.source) explore(params.source);
}
