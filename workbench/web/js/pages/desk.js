import { h, api, mount, pageHead, monthLabel, num, navigate, meta, ensureMeta, whenReady, catName, showError } from "../lib.js";
import { loadingBlock, empty, note } from "../ui.js";
import { sparkline } from "../charts.js";

export async function desk(root) {
  await ensureMeta().catch(() => {});
  const ta = h("textarea", { class: "textarea", rows: 4, style: { minHeight: "96px" }, placeholder: "Paste a report narrative to read it: labels, the sentence behind each, and similar past reports." });
  const q = h("input", { class: "input", placeholder: "Ask about reports, how two factors are associated, or a stored forecast" });
  const go = () => { if (ta.value.trim().length < 10) return; sessionStorage.setItem("analyse_text", ta.value); navigate("/analyse"); };
  const ask = text => { sessionStorage.setItem("chat_ask", text); navigate("/investigate"); };
  q.addEventListener("keydown", e => { if (e.key === "Enter" && q.value.trim()) ask(q.value.trim()); });
  const watch = h("div", {}, loadingBlock("Reading the monitor…")), recent = h("div", {});

  mount(root, pageHead("Desk", "Start a piece of work, or see what the monitor shows for the latest complete month."),
    h("div", { class: "grid g2" },
      h("div", { class: "card" }, h("h3", {}, "Analyse a report"), h("p", { class: "muted small" }, "The reader labels the narrative, quotes the sentence behind each label and finds similar reports."), ta,
        h("div", { class: "row", style: { marginTop: "10px" } }, h("button", { class: "btn primary", onclick: go }, "Analyse"), h("a", { class: "btn ghost", href: "#/data" }, "Or label a whole file"))),
      h("div", { class: "card" }, h("h3", {}, "Ask the assistant"), h("p", { class: "muted small" }, "Answers cite report numbers and are checked against the analysts' codes. It declines what it cannot support."), q,
        h("div", { class: "codes", style: { marginTop: "12px" } }, (meta.suggestions || []).slice(0, 4).map(s => h("button", { class: "chip btn-like", onclick: () => ask(s) }, s))))),
    h("section", { class: "section" }, h("h2", {}, "Watchlist", h("span", { class: "aside" }, h("a", { href: "#/monitor" }, "Open the monitor"))), watch),
    h("section", { class: "section" }, h("h2", {}, "Recent work"), recent));

  async function loadWatch() {
    try {
      const o = await whenReady(() => api.get("/monitor/overview"), 25);
      const flagged = o.series.filter(s => s.elevated);
      mount(watch,
        h("div", { class: "grid g3", style: { marginBottom: "14px" } },
          h("div", { class: "kpi" }, h("div", { class: "v" }, `${o.n_flagged} of ${o.n_defined}`), h("div", { class: "l" }, `series above their own limit in ${monthLabel(o.month)}`)),
          h("div", { class: "kpi" }, h("div", { class: "v" }, monthLabel(o.complete_through)), h("div", { class: "l" }, "latest complete month")),
          h("div", { class: "kpi" }, h("div", { class: "v" }, meta.n ? num(meta.n) : "–"), h("div", { class: "l" }, `reports on file, ${monthLabel(meta.months?.first)} to ${monthLabel(meta.months?.last)}`))),
        flagged.length ? h("div", { class: "tbox" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "Region"), h("th", {}, "Hazard category"), h("th", { class: "num" }, "Reports"), h("th", { class: "num" }, "Limit"), h("th", {}, "Last 3 years"))),
          h("tbody", {}, flagged.map(s => h("tr", { class: "click", onclick: () => navigate(`/monitor/${encodeURIComponent(s.region)}/${s.category}`) },
            h("td", {}, s.region), h("td", {}, catName(s.category)), h("td", { class: "num" }, num(s.count)), h("td", { class: "num" }, num(s.upper, 1)), h("td", {}, sparkline(s.spark, s.spark_upper, { w: 140, hgt: 28 }))))))) : empty("Nothing above its limit", `No series with a defined baseline was above its own limit in ${monthLabel(o.month)}.`),
        h("p", { class: "small muted", style: { marginTop: "8px" } }, o.note));
    } catch (e) { showError(watch, e, loadWatch); }
  }
  async function loadRecent() {
    try {
      const [c, ch] = await Promise.all([api.get("/cases"), api.get("/chats")]);
      const items = [...c.cases.slice(0, 5).map(x => ({ t: x.title, k: x.kind, d: x.updated, href: caseHref(x) })), ...ch.chats.slice(0, 5).map(x => ({ t: x.title, k: "conversation", d: x.updated, href: "/investigate/" + x.id }))].sort((a, b) => b.d.localeCompare(a.d)).slice(0, 6);
      mount(recent, items.length ? h("div", { class: "tbox" }, h("table", { class: "t" }, h("tbody", {}, items.map(i => h("tr", { class: "click", onclick: () => navigate(i.href) }, h("td", {}, i.t), h("td", { class: "small muted" }, i.k), h("td", { class: "small muted num" }, i.d.slice(0, 16))))))) :
        h("p", { class: "muted" }, "Nothing yet. Analyses, conversations and plans you save appear here."));
    } catch { mount(recent, h("p", { class: "muted" }, "Saved work is not available yet.")); }
  }
  loadWatch(); loadRecent();
}

export function caseHref(c) {
  return { analysis: "/analyse/" + c.id, chat: "/investigate", plan: "/prioritise/" + c.id, series: "/cases", upload: "/data", note: "/cases" }[c.kind] || "/cases";
}
