import { h, api, mount, pageHead, pct, num, signed, navigate, whenReady, showError, titleCase } from "../lib.js";
import { loadingBlock, note, tabs, barRow } from "../ui.js";
import { dotWhisker } from "../charts.js";
import { renderMarkdown } from "../md.js";

export async function evidence(root, params) {
  const tab = params.tab || "forecast";
  const body = h("div", {});
  const show = t => navigate("/evidence/" + t);
  mount(root, pageHead("Evidence and method", "What the project tested, what it found, and where it is weak. Numbers on this page are computed from the saved results or read from the project's own documents."),
    tabs([["forecast", "Does the text signal help?"], ["reader", "The reader"], ["limits", "Limits and audits"], ["documents", "Documents"]], tab, show), body);
  mount(body, loadingBlock("Loading…"));
  try {
    if (tab === "forecast") await forecast(body);
    else if (tab === "reader") await reader(body);
    else if (tab === "limits") await limits(body);
    else await documents(body, params.doc);
  } catch (e) { showError(body, e, () => evidence(root, params)); }
}

async function forecast(body) {
  const f = await whenReady(() => api.get("/evidence/forecast"), 60);
  const paired = (cmp, metric) => f.paired.filter(p => p.comparison === cmp && p.metric === metric).map(p => ({ label: `${p.model_name}: ${cmp}`, diff: p.diff, lo: p.lo, hi: p.hi, reading: p.reading }));
  const brier = [...paired("B vs A+", "brier"), ...paired("B vs A++", "brier")], prauc = [...paired("B vs A+", "pr_auc"), ...paired("B vs A++", "pr_auc")];
  const ci = a => `${a[0].toFixed(3)} [${a[1].toFixed(3)}, ${a[2].toFixed(3)}]`;
  mount(body,
    h("div", { class: "note info" }, h("b", {}, "The result: "), f.reading),
    h("div", { class: "grid g4", style: { margin: "16px 0" } }, h("div", { class: "kpi" }, h("div", { class: "v" }, `${f.test_months[0]} to ${f.test_months[1]}`), h("div", { class: "l" }, "test period, never used for fitting or tuning")),
      h("div", { class: "kpi" }, h("div", { class: "v" }, num(f.n_series_months)), h("div", { class: "l" }, "series-months scored")), h("div", { class: "kpi" }, h("div", { class: "v" }, num(f.positives)), h("div", { class: "l" }, "above their limit (the target)")),
      h("div", { class: "kpi" }, h("div", { class: "v" }, f.base_rate.toFixed(3)), h("div", { class: "l" }, "base rate: a model with no skill scores about this PR-AUC"))),
    h("div", { class: "card" }, h("h3", {}, "The four models"), h("p", { class: "small muted" }, "A uses weather, traffic and season. A+ adds the past counts of reports. A++ adds the share of each factor in past reports as the analysts coded it. B adds the same shares as the reader read them from the text. B against A+ and A++ is the comparison that decides the question; B against A alone proves nothing, because A+ already carries what the counts say."),
      h("div", { class: "tbox" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "Model"), h("th", {}, "Features"), h("th", { class: "num" }, "PR-AUC [95%]"), h("th", { class: "num" }, "ROC-AUC [95%]"), h("th", { class: "num" }, "Brier [95%]"))),
        h("tbody", {}, f.rows.map(r => h("tr", { style: r.group === "B" ? { background: "var(--blue-soft)" } : {} }, h("td", {}, r.model_name), h("td", { class: "small" }, r.group_name), h("td", { class: "num" }, ci(r.pr_auc)), h("td", { class: "num" }, ci(r.roc_auc)), h("td", { class: "num" }, ci(r.brier))))))),
      h("p", { class: "small muted", style: { marginTop: "8px" } }, "Lower Brier is better; higher PR-AUC is better. Intervals come from a bootstrap over whole test months.")),
    h("div", { class: "grid g2", style: { marginTop: "16px" } },
      h("div", { class: "card" }, h("h3", {}, "Brier score: B minus the control"), h("p", { class: "small muted" }, "Below zero would mean B is better. Every interval contains zero."), dotWhisker(brier, { width: 560 })),
      h("div", { class: "card" }, h("h3", {}, "PR-AUC: B minus the control"), h("p", { class: "small muted" }, "Above zero would mean B is better. Every interval contains zero."), dotWhisker(prauc, { width: 560 }))),
    h("div", { class: "note", style: { marginTop: "16px" } }, h("b", {}, "What this does not show. "), "It does not show that the text carries no information, or that elevated months cannot be forecast. With this reader, these features and this many elevated months, the test could only see a gain larger than about 0.01 in Brier score. The project also ran a nowcast with fresher text features, a longer test window and several other variants; none changed the answer (see the documents)."));
}

async function reader(body) {
  const r = await whenReady(() => api.get("/evidence/reader"));
  const axes = Object.keys(r.axes); let ax = axes[0];
  const box = h("div", {}), sel = h("div", {});
  const draw = a => {
    ax = a; const t = r.axes[a], pc = r.per_class[a];
    mount(box, h("div", { class: "tbox" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, t.columns.map((c, i) => h("th", { class: i ? "num" : "" }, c)))),
      h("tbody", {}, t.rows.map(row => h("tr", { style: row[0] === "tfidf_logreg" ? { background: "var(--blue-soft)", fontWeight: 600 } : {} }, row.map((c, i) => h("td", { class: i ? "num" : "" }, i === 0 ? ({ tfidf_logreg: "TF-IDF + logistic regression (used)", distilbert: "DistilBERT, first run", distilbert_512: "DistilBERT, fair run", mini_transformer_small: "Transformer from scratch, small", mini_transformer_base: "Transformer from scratch, base", keyword_rules: "Keyword rules", prevalence: "Most common labels only" }[c] || c) : c))))))),
      pc ? h("section", { class: "section" }, h("h2", {}, "Per label, for the reader in use"), h("div", { class: "card" }, pc.rows.map(row => barRow(row[0], parseFloat(row[3]), `F1 ${row[3]}  n=${row[4]}`, parseFloat(row[3]) < 0.4 ? "amber" : ""))), h("p", { class: "small muted" }, "Rare labels score low: there are few examples to learn from.")) : null);
  };
  mount(body, h("div", { class: "note info" }, "The reader that labels everything in the workbench is a plain TF-IDF classifier. It was compared with a fine-tuned DistilBERT, two small Transformers written from scratch, keyword rules and a language model; none beat it on micro F1."),
    h("div", { class: "row wrap", style: { margin: "14px 0 8px" } }, h("div", { class: "lab" }, "Axis"), h("div", { class: "seg" }, axes.map(a => h("button", { "aria-pressed": String(a === ax), onclick: e => { draw(a); [...e.target.parentNode.children].forEach(b => b.setAttribute("aria-pressed", String(b === e.target))); } }, titleCase(a))))), box,
    h("section", { class: "section" }, h("h2", {}, "Paired tests against the reader in use"), r.paired.map(p => h("div", { style: { marginBottom: "14px" } }, h("h3", { style: { fontSize: "13.5px", margin: "0 0 6px" } }, p.title), h("div", { class: "tbox" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, p.columns.map((c, i) => h("th", { class: i ? "num" : "" }, c)))), h("tbody", {}, p.rows.map(row => h("tr", {}, row.map((c, i) => h("td", { class: i ? "num" : "" }, c))))))))),
      h("p", { class: "small muted" }, "A difference whose interval excludes zero is a real one at this sample size. Differences are first minus second, so a negative number means the first system is worse.")),
    h("p", { class: "small muted" }, r.note, " Source: ", h("span", { class: "mono" }, r.source), "."));
  draw(ax);
}

async function limits(body) {
  const d = await api.get("/evidence/docs/limitations");
  const links = [["robustness", "Robustness audit", "How often the labels change when a narrative is reworded, edited or has typos."], ["bias", "Bias check by group", "Where the reader agrees less with the analysts, by airport status and narrative length."],
    ["assistant", "Assistant evaluation", "30 questions scored once: what it got right and the failures, listed."], ["planner", "Planner", "What the planner does and does not show."], ["evidence", "Evidence quotes", "Whether the quoted sentences support the labels."], ["llm", "The language-model experiment", "Why it is not used."]];
  mount(body, h("div", { class: "grid g3", style: { marginBottom: "18px" } }, links.map(([k, t, s]) => h("a", { class: "card", href: `#/evidence/documents/${k}`, style: { color: "inherit", textDecoration: "none" } }, h("h3", {}, t), h("p", { class: "small muted", style: { margin: 0 } }, s)))),
    h("div", { class: "card" }, renderMarkdown(d.markdown)), h("p", { class: "small muted", style: { marginTop: "8px" } }, "Source: ", h("span", { class: "mono" }, d.file)));
}

async function documents(body, key) {
  const { docs } = await api.get("/evidence/docs");
  const view = h("div", {});
  const open = async k => { mount(view, loadingBlock("Opening…")); try { const d = await api.get("/evidence/docs/" + k); mount(view, h("div", { class: "card" }, renderMarkdown(d.markdown)), h("p", { class: "small muted", style: { marginTop: "8px" } }, "Source: ", h("span", { class: "mono" }, d.file))); } catch (e) { mount(view, h("div", { class: "note bad" }, e.message)); } };
  mount(body, h("div", { class: "split", style: { gridTemplateColumns: "260px minmax(0,1fr)" } }, h("div", { class: "card flat", style: { padding: "8px" } }, docs.map(d => h("a", { href: `#/evidence/documents/${d.key}`, style: { display: "block", padding: "7px 10px", borderRadius: "3px", color: d.key === key ? "var(--blue)" : "var(--ink-2)", background: d.key === key ? "var(--blue-soft)" : "none", fontWeight: d.key === key ? 600 : 400 } }, d.title))), view));
  if (key) open(key); else mount(view, h("div", { class: "empty" }, h("b", {}, "Choose a document"), "These are the project's own write-ups, shown as written."));
}
