// Shared interface pieces: icons, report links and cards, the report drawer, label chips, bars, save and export.
import { h, api, openDrawer, mount, monthLabel, pct, num, toast, navigate, promptBox, axisName, nodeLabel, catName, titleCase } from "./lib.js";

const ICONS = {
  desk: "M3 3h7v7H3zM14 3h7v4h-7zM14 11h7v10h-7zM3 14h7v7H3z",
  analyse: "M6 3h9l4 4v14H6zM14 3v5h5M9 12h7M9 16h7",
  investigate: "M4 5h16v11H9l-5 4zM8 9h8M8 12h5",
  factors: "M6 6a2 2 0 1 0 0 .01M18 6a2 2 0 1 0 0 .01M12 18a2 2 0 1 0 0 .01M7.7 7.4l3.2 8.6M16.3 7.4l-3.2 8.6M8 6h8",
  monitor: "M3 12h4l3-8 4 16 3-8h4",
  prioritise: "M5 6h2M5 12h2M5 18h2M10 6h10M10 12h10M10 18h10",
  data: "M12 4c4.4 0 8 1.3 8 3s-3.6 3-8 3-8-1.3-8-3 3.6-3 8-3zM4 7v10c0 1.7 3.6 3 8 3s8-1.3 8-3V7M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3",
  cases: "M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z",
  evidence: "M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.8 3h10.4a2 2 0 0 0 1.8-3l-5-9V3M7.5 15h9",
  status: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM12 8v5M12 16v.01",
};
export function icon(name) {
  return h("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, h("path", { d: ICONS[name] || ICONS.status }));
}

export const loadingBlock = (t = "Working…") => h("div", { class: "loading" }, h("span", { class: "spin" }), t);
export const note = (t, cls = "") => h("div", { class: "note " + cls }, t);
export const empty = (title, text, ...actions) => h("div", { class: "empty" }, h("b", {}, title), text, actions.length ? h("div", { style: { marginTop: "12px" } }, ...actions) : null);

export function acnLink(acn, label) {
  return h("a", { class: "mono", href: "javascript:void 0", onclick: e => { e.preventDefault(); openReport(acn); } }, label || acn);
}

// the analysts' codes of a report as small chips; `hit` is a set of labels to emphasise (for example the labels the reader predicted)
export function codeChips(codes, hit = new Set(), axes = ["contributing_factor", "human_factor", "anomaly"]) {
  const out = [];
  for (const ax of axes) for (const lab of (codes?.[ax] || [])) out.push(h("span", { class: "chip" + (hit.has(lab) ? " hit" : ""), "data-tip": axisName(ax) }, lab));
  return h("div", { class: "codes" }, out.length ? out : h("span", { class: "faint small" }, "no analyst codes"));
}

export function reportCard(r, { predicted = new Set(), score = true, onOpen } = {}) {
  const open = () => (onOpen ? onOpen(r.acn) : openReport(r.acn));
  return h("div", { class: "ecard" },
    h("div", { class: "row wrap", style: { marginBottom: "4px" } }, acnLink(r.acn), h("span", { class: "muted small" }, [monthLabel(r.month), r.region].filter(Boolean).join(" · ")),
      score && r.score !== undefined && r.score !== null ? h("span", { class: "chip blue right", "data-tip": "Cosine similarity between narratives (MiniLM)" }, r.score >= 0.995 ? "same report" : "similarity " + r.score.toFixed(2)) : null),
    h("div", { class: "small", style: { color: "var(--ink-2)", marginBottom: "6px" } }, (r.snippet || "").slice(0, 260) + ((r.snippet || "").length > 260 ? "…" : "")),
    codeChips(r.human_codes, predicted), h("button", { class: "btn ghost sm", style: { marginTop: "4px", paddingLeft: 0 }, onclick: open }, "Open report"));
}

// ---- the report drawer ----------------------------------------------------------------------------------------------------
export function openReport(acn) {
  openDrawer(`Report ${acn}`, async (body, titleEl) => {
    const r = await api.get(`/reports/${acn}`, { similar: 6 });
    const same = (a, b) => new Set(a || []).size === new Set(b || []).size && [...(a || [])].every(x => (b || []).includes(x));
    const axes = ["anomaly", "contributing_factor", "primary_problem", "human_factor"];
    mount(body,
      h("div", { class: "row wrap small muted" }, h("span", {}, monthLabel(r.month)), r.region ? h("span", {}, "· " + r.region) : null, r.airport ? h("span", {}, "· airport " + r.airport) : null, r.flight_phase ? h("span", {}, "· " + r.flight_phase) : null),
      r.hazard_categories?.length ? h("div", { class: "codes", style: { margin: "8px 0" } }, r.hazard_categories.map(c => h("span", { class: "chip blue" }, catName(c)))) : null,
      h("h4", { style: { margin: "14px 0 6px" } }, "Narrative"), h("div", { class: "narr card flat" }, r.narrative),
      h("div", { class: "row", style: { margin: "10px 0 4px" } }, h("button", { class: "btn sm", onclick: () => { sessionStorage.setItem("analyse_text", r.narrative); navigate("/analyse"); } }, "Analyse this narrative")),
      h("h4", { style: { margin: "18px 0 6px" } }, "Analysts' codes and the reader's labels"),
      h("div", { class: "tbox" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "Axis"), h("th", {}, "Analysts' codes"), h("th", {}, "Reader (out of fold)"))),
        h("tbody", {}, axes.map(ax => h("tr", {}, h("td", { class: "small" }, axisName(ax)),
          h("td", {}, codeChips({ [ax]: r.human_codes[ax] }, new Set(r.predicted[ax] || []), [ax])),
          h("td", {}, h("div", { class: "codes" }, (r.predicted[ax] || []).length ? r.predicted[ax].map(l => h("span", { class: "chip" + ((r.human_codes[ax] || []).includes(l) ? " hit" : "") }, l)) : h("span", { class: "faint small" }, "none"))))))
        )),
      h("p", { class: "small muted", style: { marginTop: "8px" } }, r.note, " Green marks agreement."),
      r.similar?.length ? h("div", {}, h("h4", { style: { margin: "18px 0 8px" } }, "Similar reports"), h("div", { class: "stack-s" }, r.similar.map(s => reportCard(s, { onOpen: a => openReport(a) })))) : null);
  }, { kicker: "ASRS report" });
}

// ---- bars -------------------------------------------------------------------------------------------------------------------
export function barRow(label, share, right, cls = "", onClick) {
  return h("div", { class: "row", style: { padding: "3px 0", cursor: onClick ? "pointer" : "default" }, onclick: onClick },
    h("div", { style: { width: "42%", minWidth: "120px" }, class: "small" }, label),
    h("div", { class: "grow" }, h("div", { class: "bar " + cls }, h("i", { style: { width: Math.max(0.5, Math.min(100, share * 100)) + "%" } }))),
    h("div", { class: "mono small muted", style: { width: "74px", textAlign: "right" } }, right));
}

// ---- cases ----------------------------------------------------------------------------------------------------------------------
export async function saveCase(kind, defaultTitle, payload) {
  const title = await promptBox("Save to cases", "Title", defaultTitle);
  if (title === null) return null;
  try {
    const c = await api.post("/cases", { kind, title: title || defaultTitle, payload });
    toast("Saved to Cases"); return c;
  } catch (e) { toast(e.message, true); return null; }
}
export const exportCaseUrl = id => `/api/cases/${id}/export`;
export async function saveAndExport(kind, defaultTitle, payload) {
  const c = await saveCase(kind, defaultTitle, payload);
  if (c) window.open(exportCaseUrl(c.id), "_blank");
}

export function tabs(items, active, onChange) {
  const el = h("div", { class: "tabs", role: "tablist" });
  const draw = cur => mount(el, items.map(([id, label]) => h("button", { class: "tab", role: "tab", "aria-selected": String(id === cur), onclick: () => { draw(id); onChange(id); } }, label)));
  draw(active); return el;
}
