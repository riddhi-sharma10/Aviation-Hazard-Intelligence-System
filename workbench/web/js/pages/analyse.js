import { h, api, mount, pageHead, meta, ensureMeta, pct, num, axisName, navigate, toast, whenReady, showError, catName, nodeLabel, copy } from "../lib.js";
import { loadingBlock, note, reportCard, tabs, saveCase, saveAndExport, exportCaseUrl, empty } from "../ui.js";

const AXES = ["contributing_factor", "human_factor", "anomaly", "primary_problem"];
const AXIS_HELP = { contributing_factor: "What contributed to the event", human_factor: "Human performance factors", anomaly: "What kind of event it was", primary_problem: "The single main problem" };

export async function analyse(root, params) {
  await ensureMeta().catch(() => {});
  let current = null;                           // {text, result, stability}
  const ta = h("textarea", { class: "textarea", rows: 9, placeholder: "Paste the narrative of a report here: a pilot's or controller's account of what happened. About 100 words or more works best.", "aria-label": "Report narrative" });
  const region = h("select", { class: "select", style: { width: "190px" }, "aria-label": "Limit similar reports to a region" }, h("option", { value: "" }, "Similar reports from any region"), (meta.regions || []).map(r => h("option", { value: r }, r)));
  const words = h("span", { class: "small muted" }, "0 words");
  const out = h("div", {});
  const run = h("button", { class: "btn primary", onclick: () => analyseNow() }, "Analyse");
  ta.addEventListener("input", () => { words.textContent = `${(ta.value.match(/\w+/g) || []).length} words`; });
  ta.addEventListener("keydown", e => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") analyseNow(); });

  async function example() {
    try { const r = await whenReady(() => api.get("/reports/examples")); const e = r.examples[Math.floor(Math.random() * r.examples.length)]; ta.value = e.narrative; ta.dispatchEvent(new Event("input")); toast(`Loaded ASRS report ${e.acn}`); }
    catch (e) { toast(e.message, true); }
  }
  async function analyseNow() {
    const text = ta.value.trim();
    if (text.split(/\s+/).length < 5) { toast("Paste a narrative of at least a few sentences.", true); return; }
    run.disabled = true; mount(out, loadingBlock("Reading the narrative…"));
    try {
      const result = await whenReady(() => api.post("/analyze", { text, region: region.value || null }));
      current = { text, result, stability: null }; draw();
    } catch (e) { showError(out, e, analyseNow); }
    run.disabled = false;
  }
  function draw() {
    const { text, result: r } = current;
    const predicted = new Set(Object.values(r.predicted).flat());
    const marks = new Map();            // key -> {start,end,items}
    for (const ax of AXES) for (const row of r.labels[ax]) { const ev = row.evidence; if (!ev || ev.start === null) continue; const k = ev.start + "-" + ev.end; if (!marks.has(k)) marks.set(k, { start: ev.start, end: ev.end, items: [] }); marks.get(k).items.push(`${axisName(ax)}: ${row.label}`); }
    const narr = h("div", { class: "narr", id: "narr", style: { maxHeight: "420px" } });
    let pos = 0; const sorted = [...marks.entries()].sort((a, b) => a[1].start - b[1].start);
    for (const [k, m] of sorted) { if (m.start < pos) continue; if (m.start > pos) narr.append(text.slice(pos, m.start)); narr.append(h("mark", { "data-k": k, "data-tip": m.items.join("\n") }, text.slice(m.start, m.end))); pos = m.end; }
    narr.append(text.slice(pos));
    const focus = k => { narr.querySelectorAll("mark").forEach(x => x.classList.toggle("on", x.dataset.k === k)); const m = narr.querySelector(`mark[data-k="${k}"]`); if (m) narr.scrollTo({ top: m.offsetTop - 60, behavior: "smooth" }); };
    const labelBox = h("div", {});
    const showAxis = ax => mount(labelBox, h("p", { class: "small muted", style: { margin: "0 0 8px" } }, AXIS_HELP[ax] + ". Click a label to see its sentence."),
      r.labels[ax].length ? r.labels[ax].map(row => labelRow(row, focus)) : h("p", { class: "muted small" }, "No label on this axis reaches the reader's threshold."));
    showAxis(AXES[0]);
    mount(out,
      h("div", { class: "row wrap", style: { margin: "6px 0 14px" } }, h("span", { class: "chip" }, `${num(r.words)} words`),
        (r.hazard_categories || []).map(c => h("span", { class: "chip blue", "data-tip": "Hazard category implied by the predicted anomaly labels" }, catName(c))),
        h("span", { class: "right row" }, h("button", { class: "btn sm", onclick: save }, "Save"), h("button", { class: "btn sm", onclick: saveExport }, "Save and export"))),
      (r.warnings || []).map(w => h("div", { class: "note", style: { marginBottom: "8px" } }, w)),
      h("div", { class: "split" },
        h("div", { class: "card" }, h("h3", {}, "Narrative"), h("p", { class: "small muted", style: { margin: "0 0 8px" } }, "Highlighted sentences are the strongest evidence the reader found for a label."), narr),
        h("div", { class: "card" }, h("h3", {}, "What the reader found"), tabs(AXES.map(a => [a, axisName(a)]), AXES[0], showAxis), labelBox)),
      h("p", { class: "small muted", style: { margin: "10px 0 0" } }, r.note),
      h("section", { class: "section" }, h("h2", {}, "Similar reports", h("span", { class: "aside" }, "Green codes match a label the reader predicted")),
        r.similar.length ? h("div", { class: "grid g2" }, r.similar.map(s => reportCard(s, { predicted }))) : empty("No similar reports", "Nothing in the corpus matched closely enough.")),
      related(r),
      h("section", { class: "section" }, h("h2", {}, "Do the labels hold up?"), stabilityBox()));
  }
  function labelRow(row, focus) {
    const ev = row.evidence, k = ev && ev.start !== null ? ev.start + "-" + ev.end : null;
    return h("div", { style: { padding: "7px 0", borderBottom: "1px solid var(--line)", opacity: row.predicted ? 1 : .62, cursor: k ? "pointer" : "default" }, onclick: () => k && focus(k) },
      h("div", { class: "row" }, h("b", { class: "grow", style: { fontWeight: row.predicted ? 600 : 400 } }, row.label), !row.predicted ? h("span", { class: "chip" }, "possible") : null, h("span", { class: "mono small" }, pct(row.prob))),
      h("div", { class: "bar thin " + (row.predicted ? "" : "slate"), style: { margin: "4px 0" } }, h("i", { style: { width: row.prob * 100 + "%" } })),
      ev ? h("div", { class: "small muted" }, "“" + (ev.sentence.length > 130 ? ev.sentence.slice(0, 128) + "…" : ev.sentence) + "”", h("span", { class: "faint", "data-tip": "The model's probability for this label when it reads only that sentence" }, `  sentence alone ${pct(ev.support)}`)) : null);
  }
  function related(r) {
    if (!r.related || !r.related.length) return null;
    return h("section", { class: "section" }, h("h2", {}, "Factors that appear with these labels", h("span", { class: "aside" }, "association, not causation")),
      h("div", { class: "grid g2" }, r.related.map(g => h("div", { class: "card flat" }, h("h3", {}, g.from.label, " ", h("span", { class: "faint small", style: { fontWeight: 400 } }, axisName(g.from.axis))),
        g.edges.map(e => h("div", { class: "row small", style: { padding: "3px 0" } }, h("a", { class: "grow", href: `#/factors/${encodeURIComponent(e.source)}/${encodeURIComponent(e.target)}` }, e.to),
          h("span", { class: "muted" }, `${pct(e.cond_prob)} of the ${num(e.n_acns, 0)}+ reports`)))))),
      h("p", { class: "small muted" }, r.related_note));
  }
  function stabilityBox() {
    const box = h("div", {});
    const draw = () => {
      const st = current.stability;
      if (!st) return mount(box, h("p", { class: "muted small" }, "Reword the narrative, swap names and numbers, and add typos, then see whether the labels change. A label that flips on a harmless edit is leaning on wording, not meaning."),
        h("button", { class: "btn", onclick: check }, "Run the stability check"));
      mount(box, h("div", { class: "tbox" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "Edit"), AXES.map(a => h("th", {}, axisName(a))))), h("tbody", {},
        Object.entries(st.variants).map(([name, v]) => h("tr", {}, h("td", {}, { reword: "Reworded", entities: "Names and numbers swapped", typos: "Typos added", all: "All three" }[name] || name),
          AXES.map(a => { const x = v.axes[a]; return h("td", {}, !x.changed ? h("span", { class: "badge ok" }, "same") : h("div", { class: "codes" }, x.lost.map(l => h("span", { class: "chip", style: { textDecoration: "line-through" } }, l)), x.gained.map(l => h("span", { class: "chip blue" }, "+ " + l)))); }))))) ),
        h("p", { class: "small muted", style: { marginTop: "8px" } }, st.note));
    };
    async function check() { mount(box, loadingBlock("Re-reading the edited versions…")); try { current.stability = await api.post("/analyze/stability", { text: current.text }); draw(); } catch (e) { toast(e.message, true); current.stability = null; draw(); } }
    draw(); return box;
  }
  const title = () => "Analysis: " + current.text.slice(0, 48).replace(/\s+/g, " ") + "…";
  async function save() { const c = await saveCase("analysis", title(), { text: current.text, result: current.result, stability: current.stability }); if (c) history.replaceState(null, "", "#/analyse/" + c.id); }
  async function saveExport() { await saveAndExport("analysis", title(), { text: current.text, result: current.result, stability: current.stability }); }

  mount(root, pageHead("Analyse a report", "Read one narrative: the labels the reader assigns, the sentence behind each, and the most similar past reports.",
    h("button", { class: "btn", onclick: example }, "Load an example report")),
    h("div", { class: "card" }, ta, h("div", { class: "row wrap", style: { marginTop: "10px" } }, run, region, words, h("span", { class: "small faint right" }, h("span", { class: "kbd" }, "Ctrl"), " + ", h("span", { class: "kbd" }, "Enter")))), h("div", { style: { height: "6px" } }), out);

  if (params.id) {
    mount(out, loadingBlock("Opening the saved analysis…"));
    try { const c = await api.get("/cases/" + params.id); ta.value = c.payload.text; ta.dispatchEvent(new Event("input")); current = { text: c.payload.text, result: c.payload.result, stability: c.payload.stability || null }; draw();
      out.prepend(h("div", { class: "note info", style: { marginBottom: "10px" } }, `Saved case “${c.title}”, ${c.created.slice(0, 16)}. `, h("a", { href: exportCaseUrl(c.id), target: "_blank" }, "Open the printable briefing"))); }
    catch (e) { showError(out, e); }
  } else {
    const pre = sessionStorage.getItem("analyse_text");
    if (pre) { sessionStorage.removeItem("analyse_text"); ta.value = pre; ta.dispatchEvent(new Event("input")); analyseNow(); }
    else mount(out, h("div", { class: "empty" }, h("b", {}, "Nothing analysed yet"), "Paste a narrative above, or load a real ASRS report to see how it works."));
  }
}
