import { h, api, mount, pageHead, pct, num, navigate, toast, whenReady, showError, monthLabel, catName, axisName, confirmBox, sleep, download } from "../lib.js";
import { loadingBlock, note, barRow, tabs, empty, saveCase } from "../ui.js";
import { seriesChart } from "../charts.js";

export async function data(root, params) { return params.id ? detail(root, params.id) : home(root); }

async function home(root) {
  const body = h("div", {});
  mount(root, pageHead("Your data", "Upload your own reports as a CSV. The reader labels every narrative, and you get counts, the mix of factors and the months above their own limit. The file stays on this machine."), body);
  let step = "list", text = "", fileName = "", prev = null;
  const draw = async () => {
    if (step === "list") return list();
    if (step === "map") return mapping();
  };
  async function list() {
    mount(body, loadingBlock("Loading…"));
    let ups = []; try { ups = (await api.get("/uploads")).uploads; } catch (e) { return showError(body, e, list); }
    const file = h("input", { type: "file", accept: ".csv,.tsv,.txt,text/csv", hidden: true, onchange: () => pick(file.files[0]) });
    const zone = h("div", { class: "dropzone", tabindex: 0, role: "button", onclick: () => file.click(), onkeydown: e => { if (e.key === "Enter" || e.key === " ") file.click(); } }, h("b", { style: { color: "var(--ink)" } }, "Drop a CSV here, or click to choose one"), h("div", { class: "small", style: { marginTop: "4px" } }, "One row per report. It needs a narrative column; a date column and an ID column make the results much more useful."));
    for (const ev of ["dragenter", "dragover"]) zone.addEventListener(ev, e => { e.preventDefault(); zone.classList.add("over"); });
    for (const ev of ["dragleave", "drop"]) zone.addEventListener(ev, e => { e.preventDefault(); zone.classList.remove("over"); });
    zone.addEventListener("drop", e => pick(e.dataTransfer.files[0]));
    mount(body, zone, file, h("p", { class: "small muted", style: { margin: "8px 0 0" } }, "No file to hand? ", h("a", { href: "/api/uploads/sample.csv?n=60", download: "ahis_sample_reports.csv" }, "Download 60 real ASRS reports"), " and upload them to see the whole flow."),
      h("section", { class: "section" }, h("h2", {}, "Your uploads"), ups.length ? h("div", { class: "tbox" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "Name"), h("th", { class: "num" }, "Reports"), h("th", {}, "Period"), h("th", {}, "Uploaded"), h("th", {}, ""))),
        h("tbody", {}, ups.map(u => h("tr", { class: "click", onclick: () => navigate("/data/" + u.id) }, h("td", {}, u.name), h("td", { class: "num" }, num(u.n)), h("td", { class: "small muted" }, u.month_range ? `${monthLabel(u.month_range[0])} to ${monthLabel(u.month_range[1])}` : "undated"), h("td", { class: "small muted" }, u.created), h("td", {}, h("a", { href: "#/data/" + u.id }, "Open"))))))) : empty("No uploads yet", "Your labelled files appear here.")));
  }
  async function pick(f) {
    if (!f) return;
    fileName = f.name.replace(/\.[^.]+$/, ""); text = await f.text();
    mount(body, loadingBlock("Reading the file…"));
    try { prev = await api.post("/uploads/preview", { text }); step = "map"; draw(); } catch (e) { toast(e.message, true); step = "list"; draw(); }
  }
  function mapping() {
    const sels = {}, mk = (key, label, req) => { const s = h("select", { class: "select" }, h("option", { value: "" }, req ? "Choose a column…" : "None"), prev.columns.map(c => h("option", { value: c, selected: prev.mapping[key] === c }, c))); sels[key] = s; return h("div", { class: "field" }, h("label", {}, label + (req ? "" : " (optional)")), s); };
    const name = h("input", { class: "input", value: fileName });
    const run = async () => {
      if (!sels.narrative.value) { toast("Choose the narrative column.", true); return; }
      const mapp = Object.fromEntries(Object.entries(sels).map(([k, s]) => [k, s.value || null]));
      mount(body, h("div", { class: "card" }, h("h3", {}, "Reading your reports"), h("div", { class: "bar", style: { margin: "12px 0" } }, h("i", { id: "pb", style: { width: "2%" } })), h("div", { class: "small muted", id: "pt" }, "Starting…")));
      try {
        const { job } = await whenReady(() => api.post("/uploads", { name: name.value.trim() || fileName, text, mapping: mapp }));
        for (;;) { const j = await api.get("/jobs/" + job); const p = j.total ? j.done / j.total : 0; document.getElementById("pb").style.width = Math.max(2, p * 100) + "%"; document.getElementById("pt").textContent = `${num(j.done)} of ${num(j.total)} reports labelled`;
          if (j.state === "done") return navigate("/data/" + j.result.id); if (j.state === "error") throw new Error(j.error); await sleep(700); }
      } catch (e) { toast(e.message, true); step = "map"; draw(); }
    };
    mount(body, h("div", { class: "steps" }, h("span", {}, "1 Choose file"), h("span", { class: "on" }, "2 Match columns"), h("span", {}, "3 Results")),
      h("div", { class: "card" }, h("h3", {}, `${num(prev.n_rows)} rows found`), h("p", { class: "small muted" }, "Tell the workbench which column is which. The reader uses only the narrative; the date is used for the monthly counts."),
        h("div", { class: "grid g2" }, mk("narrative", "Narrative", true), mk("id", "Report ID"), mk("date", "Date or month"), mk("region", "Region or airport")), h("div", { class: "field", style: { marginTop: "12px", maxWidth: "380px" } }, h("label", {}, "Name this upload"), name)),
      h("section", { class: "section" }, h("h2", {}, "First rows"), h("div", { class: "tbox" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, prev.columns.map(c => h("th", {}, c)))), h("tbody", {}, prev.sample.map(r => h("tr", {}, prev.columns.map(c => h("td", { class: "small" }, r[c] || ""))))))),
        prev.n_rows > prev.limits.max_rows ? note(`Only the first ${num(prev.limits.max_rows)} usable reports are read.`) : null),
      h("div", { class: "row", style: { marginTop: "16px" } }, h("button", { class: "btn primary", onclick: run }, "Label these reports"), h("button", { class: "btn", onclick: () => { step = "list"; draw(); } }, "Back")));
  }
  draw();
}

async function detail(root, id) {
  const body = h("div", {}); mount(root, h("div", { class: "small", style: { marginBottom: "8px" } }, h("a", { href: "#/data" }, "← Your data")), body, h("div", { style: { height: "1px" } }));
  mount(body, loadingBlock("Opening…"));
  let m; try { m = await api.get("/uploads/" + id); } catch (e) { return showError(body, e); }
  const s = m.summary; const AX = ["contributing_factor", "human_factor", "anomaly", "primary_problem"];
  const tableBox = h("div", {}); let filter = "", q = "", offset = 0;
  async function rows() {
    mount(tableBox, loadingBlock("Loading reports…"));
    const r = await api.get(`/uploads/${id}/rows`, { offset, limit: 20, label: filter || undefined, q: q || undefined });
    mount(tableBox, h("div", { class: "tbox" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "ID"), h("th", {}, "Month"), h("th", {}, "Narrative"), h("th", {}, "Contributing factors"), h("th", {}, "Human factors"), h("th", {}, "Hazard"))),
      h("tbody", {}, r.rows.map(x => h("tr", {}, h("td", { class: "mono small nowrap" }, x.id), h("td", { class: "small nowrap" }, x.month ? monthLabel(x.month) : ""), h("td", { class: "small", style: { maxWidth: "380px" } }, x.narrative.slice(0, 220) + (x.narrative.length > 220 ? "…" : "")),
        h("td", { class: "small" }, x.contributing_factor), h("td", { class: "small" }, x.human_factor), h("td", { class: "small" }, x.hazard_categories.split("; ").map(catName).join("; "))))))),
      h("div", { class: "row", style: { marginTop: "8px" } }, h("span", { class: "small muted" }, `${num(r.total)} report${r.total === 1 ? "" : "s"}${filter ? ` with “${filter}”` : ""}`), h("span", { class: "right row" },
        h("button", { class: "btn sm", disabled: offset === 0, onclick: () => { offset = Math.max(0, offset - 20); rows(); } }, "Previous"), h("button", { class: "btn sm", disabled: offset + 20 >= r.total, onclick: () => { offset += 20; rows(); } }, "Next"))));
  }
  const axisBox = h("div", {}), showAx = ax => mount(axisBox, (s.axes[ax] || []).map(r => barRow(r.label, r.share, `${pct(r.share)}  ${num(r.n)}`, "", () => { filter = r.label; offset = 0; rows(); window.scrollTo({ top: tableBox.offsetTop - 60, behavior: "smooth" }); })));
  const mt = s.monthly_total, catBars = (s.categories || []).filter(c => c.n).map(c => barRow(catName(c.label), c.share, `${pct(c.share)}  ${num(c.n)}`, "amber", () => { filter = c.label; offset = 0; rows(); }));
  mount(body, pageHead(m.name, `${num(s.n)} reports labelled · uploaded ${m.created}` + (s.month_range ? ` · ${monthLabel(s.month_range[0])} to ${monthLabel(s.month_range[1])}` : ""),
    h("a", { class: "btn", href: `/api/uploads/${id}/download` }, "Download labelled CSV"), h("button", { class: "btn danger", onclick: async () => { if (await confirmBox("Delete this upload?", "The labelled file will be removed from this machine.")) { await api.del("/uploads/" + id); navigate("/data"); } } }, "Delete")),
    note(s.note, "info"), (Object.values(s.skipped || {}).some(v => v)) ? h("div", { class: "note", style: { marginTop: "8px" } }, `Skipped: ${s.skipped.empty_or_short} with fewer than 8 words` + (s.skipped.over_limit ? `, ${s.skipped.over_limit} over the row limit` : "") + ".") : null,
    h("div", { class: "grid g4", style: { margin: "16px 0" } }, h("div", { class: "kpi" }, h("div", { class: "v" }, num(s.n)), h("div", { class: "l" }, "reports labelled")), h("div", { class: "kpi" }, h("div", { class: "v" }, num(s.dated)), h("div", { class: "l" }, "with a readable date")),
      h("div", { class: "kpi" }, h("div", { class: "v" }, num(s.words.median)), h("div", { class: "l" }, "median words per narrative")), h("div", { class: "kpi" }, h("div", { class: "v" }, mt ? `${mt.defined_months}` : "–"), h("div", { class: "l" }, "months with a defined baseline"))),
    mt ? h("div", { class: "card" }, h("h3", {}, "Reports per month"), monthlyChart(mt), mt.defined_months ? h("p", { class: "small muted", style: { margin: "6px 0 0" } }, "Amber is the limit (mean + 1 SD of the previous 12 months); red months are above it. The same rule the project uses on ASRS.") : note("Fewer than 13 months of dates, so no month has a baseline yet.")) : note("No dates were mapped, so there are no monthly counts."),
    Object.keys(s.monthly_by_category || {}).length ? h("section", { class: "section" }, h("h2", {}, "By hazard category"), h("div", { class: "grid g2" }, Object.entries(s.monthly_by_category).map(([k, v]) => h("div", { class: "card" }, h("h3", {}, catName(k)), monthlyChart(v, 380, 150))))) : null,
    h("div", { class: "split", style: { marginTop: "22px" } }, h("div", { class: "card" }, h("h3", {}, "What the reports carry"), tabs(AX.map(a => [a, axisName(a)]), AX[0], showAx), axisBox, h("p", { class: "small muted" }, "Click a bar to list those reports below.")),
      h("div", { class: "card" }, h("h3", {}, "Hazard categories"), catBars.length ? catBars : h("p", { class: "muted small" }, "None implied."), s.regions ? [h("h3", { style: { marginTop: "16px" } }, "Regions"), s.regions.slice(0, 8).map(r => barRow(r.label, r.n / s.n, num(r.n)))] : null)),
    h("section", { class: "section" }, h("h2", {}, "Reports", h("span", { class: "aside" }, filter ? h("button", { class: "btn ghost sm", onclick: () => { filter = ""; offset = 0; rows(); } }, `Clear “${filter}”`) : "")),
      h("div", { class: "row", style: { marginBottom: "8px" } }, h("input", { class: "input", style: { maxWidth: "320px" }, placeholder: "Search the narratives or IDs", onkeydown: e => { if (e.key === "Enter") { q = e.target.value; offset = 0; rows(); } } })), tableBox));
  showAx(AX[0]); rows();
}

function monthlyChart(mt, width = 920, height = 230) {
  const months = mt.months.map((mo, i) => ({ month: mo, count: mt.counts[i], upper: mt.upper[i], baseline_mean: mt.mean[i], elevated: mt.elevated[i], partial: false }));
  return seriesChart(months, { width, height });
}
