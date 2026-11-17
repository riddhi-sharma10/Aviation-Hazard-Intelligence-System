import { h, api, mount, pageHead, pct, num, navigate, toast, whenReady, showError, monthLabel, catName, ensureMeta, download } from "../lib.js";
import { loadingBlock, note, reportCard, saveCase, saveAndExport, empty } from "../ui.js";
import { sparkline, seriesChart, forecastChart } from "../charts.js";

const TREND = { up: ["↑", "Up", "The latest 12 complete months averaged at least 25% above the 12 before"], down: ["↓", "Down", "The latest 12 complete months averaged at least 20% below the 12 before"], flat: ["→", "Level", "Within 20% to 25% of the 12 months before"], unknown: ["–", "", "Not enough history"] };

export async function monitor(root, params) {
  await ensureMeta().catch(() => {});
  return params.region ? detail(root, params.region, params.category) : overview(root);
}

async function overview(root) {
  const body = h("div", {}), sel = h("select", { class: "select", style: { width: "170px" }, "aria-label": "Month" });
  mount(root, pageHead("Monitor", "Monthly reports per region and hazard category, each against its own recent past. Counts are of filed reports, not of incidents."), body);
  async function load(month) {
    mount(body, loadingBlock("Reading the monitor…"));
    try {
      const o = await whenReady(() => api.get("/monitor/overview", { month }));
      const months = []; let p = o.last_month; for (let i = 0; i < 30; i++) { months.push(p); p = shift(p, -1); }
      mount(sel, months.map(m => h("option", { value: m, selected: m === o.month }, monthLabel(m) + (m > o.complete_through ? "  (still filling)" : ""))));
      sel.onchange = () => load(sel.value);
      const group = (title, rows) => rows.length ? [h("tr", { class: "grp" }, h("td", { colspan: 8 }, title)), ...rows.map(row)] : [];
      const row = s => h("tr", { class: "click", onclick: () => navigate(`/monitor/${encodeURIComponent(s.region)}/${s.category}`) },
        h("td", {}, s.region), h("td", {}, catName(s.category)), h("td", { class: "num" }, num(s.count)), h("td", { class: "num" }, s.upper === null ? "–" : s.upper.toFixed(1)),
        h("td", {}, s.elevated === null ? h("span", { class: "badge mute" }, "no baseline") : s.elevated ? h("span", { class: "badge elev" }, "above limit") : h("span", { class: "badge ok" }, "within")),
        h("td", { class: "num" }, `${s.months_elevated_last_12} of 12`), h("td", { "data-tip": TREND[s.trend][2] }, TREND[s.trend][0] + " " + TREND[s.trend][1]), h("td", {}, sparkline(s.spark, s.spark_upper, { w: 130, hgt: 28 })));
      mount(body,
        h("div", { class: "row wrap", style: { marginBottom: "14px" } }, h("div", { class: "field" }, h("label", {}, "Month"), sel),
          h("div", { class: "grow" }), h("div", { class: "kpi", style: { minWidth: "220px" } }, h("div", { class: "v" }, `${o.n_flagged} of ${o.n_defined}`), h("div", { class: "l" }, `series above their own limit in ${monthLabel(o.month)}`))),
        o.month > o.complete_through ? note(`${monthLabel(o.month)} is still filling: reports for a month keep arriving for about ${o.filing_lag} months, so its count is probably an undercount and "within the limit" may change. The latest complete month is ${monthLabel(o.complete_through)}.`) : null,
        h("div", { class: "tbox", style: { marginTop: "12px" } }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "Region"), h("th", {}, "Hazard category"), h("th", { class: "num" }, "Reports"), h("th", { class: "num" }, "Limit"), h("th", {}, "This month"), h("th", { class: "num" }, "Above limit, last 12"), h("th", {}, "Trend"), h("th", {}, "Last 3 years"))),
          h("tbody", {}, group("Series with enough reports to forecast", o.series.filter(s => s.viable)), group("Thin series, shown for context only", o.series.filter(s => !s.viable))))),
        h("div", { class: "grid g2", style: { marginTop: "16px" } },
          h("div", { class: "card flat" }, h("h3", {}, "How to read this"), h("p", { class: "small muted", style: { margin: 0 } }, "The limit of a month is the mean plus one standard deviation of the same series' previous 12 months, so it uses only the past. A count above it is flagged. About one month in four is flagged by construction, so a single flag is a prompt to look, not a finding.")),
          h("div", { class: "card flat" }, h("h3", {}, "What it is not"), h("p", { class: "small muted", style: { margin: 0 } }, o.note))));
    } catch (e) { showError(body, e, () => load(month)); }
  }
  load(null);
}

const shift = (m, by) => { const [y, mo] = m.split("-").map(Number), n = y * 12 + mo - 1 + by; return `${Math.floor(n / 12)}-${String(n % 12 + 1).padStart(2, "0")}`; };

async function detail(root, region, category) {
  const body = h("div", {});
  mount(root, h("div", { class: "small", style: { marginBottom: "8px" } }, h("a", { href: "#/monitor" }, "← Monitor")), body);
  mount(body, loadingBlock("Reading the series…"));
  let d;
  try { d = await whenReady(() => api.get("/monitor/series", { region, category })); } catch (e) { return showError(body, e); }
  const months = d.months; let sel = months.length - 1 - (months.filter(m => m.partial).length);   // start on the latest complete month
  const chartBox = h("div", {}), fcBox = h("div", {}), panel = h("div", {});
  const t = d.trend, tr = TREND[t.direction];
  const done = months.filter(m => !m.partial && m.elevated !== null), elevN = done.slice(-12).filter(m => m.elevated).length;

  function drawChart() { mount(chartBox, seriesChart(months, { selected: sel, onPick: i => { sel = i; drawChart(); drawFc(); drawPanel(); } })); }
  function drawFc() {
    if (!d.viable) return mount(fcBox, note("This series is too thin for the project's forecast comparison (it needs at least two reports a month on average and 24 months with a defined baseline), so there is no forecast row for it."));
    const c = forecastChart(months, d.base_rate, { selected: sel, onPick: i => { sel = i; drawChart(); drawFc(); drawPanel(); } });
    mount(fcBox, c, c.names && c.names.length ? h("div", { class: "legend", style: { marginTop: "6px" } }, c.names.map((n, i) => h("span", {}, h("i", { style: { background: i ? "var(--teal)" : "var(--blue)" } }), n)), h("span", {}, h("i", { class: "box", style: { background: "var(--red)", borderRadius: "50%" } }), "elevated month"), h("span", {}, h("i", { style: { background: "var(--ink)", opacity: .6, height: "1px" } }), "base rate")) : null);
  }
  async function drawPanel() {
    const m = months[sel]; if (!m) return;
    const ctx = Object.entries(d.context_labels).filter(([k]) => m.context[k] !== null);
    mount(panel, h("div", { class: "card" }, h("div", { class: "row wrap", style: { marginBottom: "8px" } }, h("h3", { class: "grow" }, monthLabel(m.month), m.partial ? h("span", { class: "chip", style: { marginLeft: "8px" } }, "still filling") : null),
      m.elevated === null ? h("span", { class: "badge mute" }, "no baseline yet") : m.elevated ? h("span", { class: "badge elev" }, "above limit") : h("span", { class: "badge ok" }, "within limit")),
      h("div", { class: "grid g2" }, h("dl", { class: "kv" }, h("dt", {}, "Reports"), h("dd", {}, num(m.count)), h("dt", {}, "Baseline mean"), h("dd", {}, m.baseline_mean === null ? "–" : m.baseline_mean.toFixed(1)), h("dt", {}, "Limit (mean + 1 SD)"), h("dd", {}, m.upper === null ? "–" : m.upper.toFixed(1)),
        m.forecast ? [h("dt", {}, "Forecast (control)"), h("dd", {}, Object.entries(m.forecast).map(([k, v]) => `${k} ${pct(v)}`).join(" · ")), h("dt", {}, "What happened"), h("dd", {}, m.actual === 1 ? "elevated" : "not elevated")] : null,
        m.expert !== null ? [h("dt", {}, "Expert rules"), h("dd", {}, pct(m.expert) + " (baseline)")] : null, m.ae_score !== null ? [h("dt", {}, "Weather-traffic anomaly"), h("dd", { "data-tip": "Reconstruction error of a small autoencoder on that region-month's weather and traffic. Higher = more unusual. It added nothing to the forecasts (Phase 4)." }, m.ae_score.toFixed(2) + " (baseline)")] : null),
        h("dl", { class: "kv" }, ctx.length ? ctx.map(([k, lab]) => [h("dt", {}, lab), h("dd", {}, num(m.context[k], Math.abs(m.context[k]) < 1 ? 3 : Math.abs(m.context[k]) < 100 ? 1 : 0))]) : h("div", { class: "small muted" }, "No weather or traffic context for this month."))),
      h("div", { id: "mrep", style: { marginTop: "12px" } }, loadingBlock("Loading the month's reports…"))));
    try {
      const r = await api.get("/series/reports", { region, category, month: m.month, limit: 12 });
      const box = panel.querySelector("#mrep"); if (!box) return;
      mount(box, h("h4", { style: { margin: "0 0 8px" } }, `Reports in this month (${r.reports.length}${r.reports.length === 12 ? " shown" : ""})`), r.reports.length ? h("div", { class: "grid g2" }, r.reports.map(x => reportCard(x, { score: false }))) : h("p", { class: "muted small" }, "No reports."));
    } catch { /* the panel stays useful without the list */ }
  }
  const csv = () => { const cols = ["month", "count", "baseline_mean", "baseline_sd", "upper", "elevated", "still_filling"]; download(`${region}_${category}.csv`.replace(/\s+/g, "_"), [cols.join(","), ...months.map(m => [m.month, m.count, m.baseline_mean ?? "", m.baseline_sd ?? "", m.upper ?? "", m.elevated === null ? "" : +m.elevated, +m.partial].join(","))].join("\n"), "text/csv"); };
  const payload = () => ({ detail: d });
  mount(body, pageHead(`${region}: ${catName(category)}`, d.viable ? "One of the series with enough reports to forecast." : "A thin series: counts are shown for context, with no forecast.",
    h("button", { class: "btn", onclick: csv }, "Download CSV"), h("button", { class: "btn", onclick: () => saveCase("series", `${region} ${catName(category)}`, payload()) }, "Save"), h("button", { class: "btn", onclick: () => saveAndExport("series", `${region} ${catName(category)}`, payload()) }, "Save and export")),
    h("div", { class: "grid g4", style: { marginBottom: "16px" } },
      h("div", { class: "kpi" }, h("div", { class: "v" }, `${elevN} of 12`), h("div", { class: "l" }, "latest complete months above the limit")),
      h("div", { class: "kpi" }, h("div", { class: "v" }, d.base_rate === null ? "–" : pct(d.base_rate)), h("div", { class: "l" }, "base rate: share of months above the limit before 2024")),
      h("div", { class: "kpi" }, h("div", { class: "v" }, tr[0] + " " + tr[1]), h("div", { class: "l", "data-tip": tr[2] }, t.recent_mean === null ? "trend: not enough history" : `trend: ${t.recent_mean.toFixed(1)} a month against ${t.earlier_mean.toFixed(1)} before`)),
      h("div", { class: "kpi" }, h("div", { class: "v" }, d.forecast_n ? `${d.forecast_hits} of ${d.forecast_n}` : "–"), h("div", { class: "l" }, "months above the limit in the backtest period"))),
    h("div", { class: "card" }, h("h3", {}, "Monthly reports against the limit"), h("div", { class: "legend", style: { margin: "4px 0 8px" } },
      h("span", {}, h("i", {}), "reports"), h("span", {}, h("i", { style: { background: "var(--amber)" } }), "limit (past 12 months' mean + 1 SD)"), h("span", {}, h("i", { class: "box", style: { background: "var(--red)", borderRadius: "50%" } }), "above the limit"), h("span", {}, h("i", { class: "box", style: { background: "var(--line-2)" } }), "still filling")), chartBox),
    h("div", { class: "card", style: { marginTop: "16px" } }, h("h3", {}, "Backtest forecasts and what happened"), h("p", { class: "small muted", style: { margin: "0 0 8px" } }, d.note), fcBox,
      h("div", { class: "note", style: { marginTop: "10px" } }, d.caveat)),
    h("div", { style: { height: "16px" } }), panel);
  drawChart(); drawFc(); drawPanel();
}
