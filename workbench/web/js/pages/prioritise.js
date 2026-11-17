import { h, api, mount, pageHead, pct, num, toast, whenReady, showError, monthLabel, catName, ensureMeta, nodeLabel } from "../lib.js";
import { loadingBlock, note, acnLink, saveCase, saveAndExport, exportCaseUrl, barRow } from "../ui.js";

const FIELDS = [["max_items", "Items in the plan", "How many series-months to look at in total"], ["max_per_region", "At most per region", "Spreads the work across regions"],
  ["max_per_category", "At most per hazard category", "Spreads the work across kinds of hazard"], ["min_reports", "At least this many reports each", "An item needs this many supporting reports"], ["window_months", "Candidate months", "How many of the latest complete months compete"]];

export async function prioritise(root, params) {
  await ensureMeta().catch(() => {});
  const body = h("div", {}), out = h("div", {});
  mount(root, pageHead("Prioritise", "Choose which series-months to look at first, within limits you set. A method for organising a review, not a measure of risk."), body);
  let opt;
  try { opt = await whenReady(() => api.get("/plan/options")); } catch (e) { return showError(body, e); }
  const inputs = {}, d = opt.defaults;
  const month = h("select", { class: "select", "aria-label": "Planning month" });
  const monthsList = []; { let [y, m] = opt.months.last.split("-").map(Number); const [fy, fm] = opt.months.first.split("-").map(Number); while (y > fy || (y === fy && m >= fm)) { monthsList.push(`${y}-${String(m).padStart(2, "0")}`); m--; if (m === 0) { m = 12; y--; } } }
  mount(month, monthsList.map(m => h("option", { value: m, selected: m === opt.months.default }, monthLabel(m))));
  const solver = h("select", { class: "select" }, opt.solvers.map(s => h("option", { value: s.id, selected: s.id === "optimized" }, s.name)));
  const useGraph = h("input", { type: "checkbox" });
  const theme = h("input", { type: "range", class: "range", min: 0, max: 1, step: 0.1, value: d.weights.theme_share });
  const themeVal = h("span", { class: "mono small" }, d.weights.theme_share.toFixed(1)); theme.oninput = () => { themeVal.textContent = (+theme.value).toFixed(1); };
  const fieldEls = FIELDS.map(([k, lab, tip]) => { const i = h("input", { class: "input", type: "number", min: 1, max: 12, value: d[k], style: { width: "80px" } }); inputs[k] = i; return h("div", { class: "field", "data-tip": tip }, h("label", {}, lab), i); });
  const run = h("button", { class: "btn primary", onclick: go }, "Build the plan");
  const reset = () => { FIELDS.forEach(([k]) => { inputs[k].value = d[k]; }); theme.value = d.weights.theme_share; themeVal.textContent = d.weights.theme_share.toFixed(1); useGraph.checked = false; solver.value = "optimized"; month.value = opt.months.default; };
  let result = null;

  async function go() {
    const limits = Object.fromEntries(FIELDS.map(([k]) => [k, +inputs[k].value])); limits.weights = { theme_share: +theme.value };
    run.disabled = true; mount(out, loadingBlock("Searching for the best plan…"));
    try { result = await api.post("/plan", { month: month.value, limits, solver: solver.value, use_graph: useGraph.checked }); draw(); }
    catch (e) { mount(out, h("div", { class: "note bad" }, e.message)); }
    run.disabled = false;
  }
  function draw() {
    const r = result, t = r.stats;
    const save = () => saveCase("plan", `Plan for ${monthLabel(r.month)}`, { result: r }), exp = () => saveAndExport("plan", `Plan for ${monthLabel(r.month)}`, { result: r });
    mount(out,
      h("div", { class: "row wrap", style: { margin: "4px 0 12px" } }, h("h2", { style: { fontSize: "17px" } }, `Plan for ${monthLabel(r.month)}`), h("span", { class: "chip" }, `candidates: ${r.candidate_months.map(monthLabel).join(", ")}`),
        h("span", { class: "badge " + (r.valid ? "ok" : "elev") }, r.valid ? "all limits met" : "limits broken"), h("span", { class: "right row" }, h("button", { class: "btn sm", onclick: save }, "Save"), h("button", { class: "btn sm", onclick: exp }, "Save and export"))),
      r.plan.length ? h("div", { class: "stack-s" }, r.plan.map(planItem)) : h("div", { class: "empty" }, h("b", {}, "No eligible items"), "Loosen the minimum number of reports, or widen the candidate window."),
      h("div", { class: "grid g3", style: { margin: "16px 0" } }, h("div", { class: "kpi" }, h("div", { class: "v" }, r.total_score.toFixed(2)), h("div", { class: "l" }, "total score of the plan")), h("div", { class: "kpi" }, h("div", { class: "v" }, `${r.n_eligible} of ${r.n_candidates}`), h("div", { class: "l" }, "candidates eligible with a positive score")),
        h("div", { class: "kpi" }, h("div", { class: "v" }, num(t.nodes)), h("div", { class: "l" }, `search nodes, ${t.seconds}s${t.optimal ? ", proven best" : ""}`))),
      r.comparison ? h("section", { class: "section" }, h("h2", {}, "The three solvers on this problem"), h("div", { class: "tbox" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "Solver"), h("th", { class: "num" }, "Plan score"), h("th", { class: "num" }, "Nodes searched"), h("th", { class: "num" }, "Seconds"), h("th", {}, "Result"))),
        h("tbody", {}, Object.values(r.comparison).map(c => h("tr", {}, h("td", {}, c.name), h("td", { class: "num" }, c.score.toFixed(3)), h("td", { class: "num" }, num(c.nodes)), h("td", { class: "num" }, c.seconds), h("td", {}, c.timed_out ? h("span", { class: "badge warn" }, "stopped at the node cap") : c.at_best ? h("span", { class: "badge ok" }, "best score") : h("span", { class: "badge mute" }, "below the best")))))),
        h("p", { class: "small muted", style: { marginTop: "8px" } }, "Greedy takes the best score first. Plain backtracking tries every feasible plan. The optimised search adds forward checking, ordering and a bound, so it proves the best plan with far fewer nodes. When the limits are loose greedy is usually already best; when they bind it often is not."))) : null,
      h("section", { class: "section" }, h("h2", {}, "All candidates"), candidates(r)),
      h("div", { class: "note", style: { marginTop: "16px" } }, r.note));
  }
  function planItem(it) {
    const c = it.components, theme = it.theme_label ? nodeLabel(it.theme_label) : null;
    return h("div", { class: "card" }, h("div", { class: "row wrap top" }, h("div", { class: "kpi", style: { padding: "6px 14px", minWidth: "54px", textAlign: "center" } }, h("div", { class: "v", style: { fontSize: "20px" } }, "#" + it.rank)),
      h("div", { class: "grow" }, h("div", { class: "row wrap" }, h("a", { href: `#/monitor/${encodeURIComponent(it.region)}/${it.category}`, style: { fontWeight: 600, fontSize: "15px" } }, `${it.region} · ${it.category_name || catName(it.category)}`), h("span", { class: "muted" }, monthLabel(it.month)),
        it.elevated ? h("span", { class: "badge elev" }, "was above its limit") : null),
        h("div", { class: "small muted", style: { margin: "3px 0 8px" } }, `${it.n_reports} reports; ${it.excess_sd.toFixed(1)} SD ${it.excess_sd >= 0 ? "above" : "below"} a baseline of ${it.baseline_mean === null ? "–" : it.baseline_mean.toFixed(1)} a month` + (theme ? `; the share of "${theme}" rose ${(it.theme_share * 100).toFixed(0)} points` : "")),
        barRow("Excess over baseline", c.excess ?? 0, (c.excess ?? 0).toFixed(2)), barRow("Rise of one label's share", c.theme ?? 0, (c.theme ?? 0).toFixed(2), "amber"), r_graph(it, c),
        h("div", { class: "small", style: { marginTop: "8px" } }, "Reports: ", it.acns.slice(0, 6).map((a, i) => [i ? ", " : "", acnLink(a)]), it.n_acns > 6 ? ` and ${it.n_acns - 6} more` : "")),
      h("div", { class: "kpi", style: { textAlign: "center" } }, h("div", { class: "v" }, it.score.toFixed(2)), h("div", { class: "l" }, "score"))));
  }
  const r_graph = (it, c) => result.weights.graph_path > 0 ? barRow("Graph path strength", c.graph ?? 0, (c.graph ?? 0).toFixed(2), "green") : null;
  function candidates(r) {
    return h("details", {}, h("summary", { class: "small", style: { cursor: "pointer", color: "var(--muted)", marginBottom: "8px" } }, `Show all ${r.candidates.length} candidates (alphabetical, not ranked)`),
      h("div", { class: "tbox" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "Series"), h("th", {}, "Month"), h("th", { class: "num" }, "Reports"), h("th", { class: "num" }, "SD above"), h("th", { class: "num" }, "Score"), h("th", {}, "Status"))),
        h("tbody", {}, r.candidates.map(c => h("tr", {}, h("td", {}, `${c.region} · ${c.category_name || catName(c.category)}`), h("td", {}, monthLabel(c.month)), h("td", { class: "num" }, c.n_reports), h("td", { class: "num" }, c.baseline_ok ? c.excess_sd.toFixed(1) : "–"), h("td", { class: "num" }, c.score.toFixed(2)),
          h("td", { class: "small" }, c.eligible ? (r.plan.some(p => p.item_id === c.item_id) ? h("span", { class: "badge blue" }, "in the plan") : "eligible") : h("span", { class: "muted", "data-tip": c.why_not.join("\n") }, "not eligible"))))))));
  }
  mount(body, h("div", { class: "card" }, h("div", { class: "grid g3" }, h("div", { class: "field" }, h("label", {}, "Planning month"), month), h("div", { class: "field" }, h("label", {}, "Solver"), solver),
    h("div", { class: "field" }, h("label", {}, "Weight of the label-share rise ", themeVal), theme)),
    h("div", { class: "row wrap top", style: { margin: "14px 0" } }, fieldEls), h("label", { class: "check small", style: { marginBottom: "12px" } }, useGraph, "Add the graph-path term (an association between the theme and the hazard category; weight 0.5)"),
    h("div", { class: "row" }, run, h("button", { class: "btn ghost", onclick: reset }, "Reset to the project's defaults"), h("span", { class: "small faint" }, `Candidates are complete months only: at most ${opt.months.filing_lag + 1} months before the planning month.`))),
    h("div", { style: { height: "16px" } }), out);
  if (params.id) {
    mount(out, loadingBlock("Opening the saved plan…"));
    try { const c = await api.get("/cases/" + params.id); result = c.payload.result; month.value = result.month; FIELDS.forEach(([k]) => { if (result.limits[k]) inputs[k].value = result.limits[k]; }); draw();
      out.prepend(h("div", { class: "note info", style: { marginBottom: "10px" } }, `Saved plan “${c.title}”, ${c.created.slice(0, 16)}. `, h("a", { href: exportCaseUrl(c.id), target: "_blank" }, "Open the printable briefing"))); } catch (e) { showError(out, e); }
  } else go();
}
