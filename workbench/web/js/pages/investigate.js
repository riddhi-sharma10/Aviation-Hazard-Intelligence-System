import { h, api, mount, pageHead, meta, ensureMeta, pct, num, navigate, toast, whenReady, monthLabel, axisName, catName, nodeLabel, confirmBox } from "../lib.js";
import { loadingBlock, acnLink, codeChips, saveCase, note } from "../ui.js";
import { pathChain } from "../charts.js";

const STARTERS = [
  ["Reports", ["Show me reports about fatigue in the Southern region", "Find reports about runway incursions in the Western-Pacific region", "Show me reports about workload and weather"]],
  ["How factors link", ["How is fatigue associated with workload?", "How are staffing and communication breakdown associated?", "Does time pressure lead to procedure problems?"]],
  ["Stored forecasts", ["Forecast elevated procedural deviation reports in Eastern in 2025-03", "Forecast elevated airspace conflict reports in Great Lakes in 2024-08"]],
];
const STATUS_TEXT = { supported: "in the analysts' codes", not_supported: "not in the analysts' codes", cannot_tell: "cannot be checked" };

export async function investigate(root, params) {
  await ensureMeta().catch(() => {});
  let chatId = params.id || null, busy = false;
  const log = h("div", { class: "chat-log", "aria-live": "polite" }), list = h("div", { class: "chat-list" });
  const input = h("input", { class: "input", placeholder: "Ask about reports, how two factors are associated, or a stored forecast", "aria-label": "Your question", maxlength: 2000 });
  const sendBtn = h("button", { class: "btn primary", onclick: () => send() }, "Ask");
  input.addEventListener("keydown", e => { if (e.key === "Enter") send(); });

  function bubbleUser(t) { return h("div", { class: "msg user" }, t); }
  function bubbleBot(m) {
    const checks = checkLine(m);
    return h("div", { class: "msg bot" },
      m.rewrite_note ? h("div", { class: "small muted", style: { marginBottom: "4px", fontStyle: "italic" } }, m.rewrite_note) : null,
      h("div", { class: "row", style: { marginBottom: "4px" } }, m.refused ? h("span", { class: "badge warn" }, "Declined" + (m.reason ? ": " + m.reason.replace(/_/g, " ") : "")) : null),
      h("div", { class: "text" }, m.text),
      m.cards && m.cards.length ? h("div", { class: "cards" }, m.cards.map(c => card(c, m))) : null, checks,
      m.suggestions && m.suggestions.length ? h("div", { class: "codes", style: { marginTop: "10px" } }, m.suggestions.map(s => h("button", { class: "chip btn-like", onclick: () => send(s) }, s))) : null);
  }
  function statusFor(m, unit) { const it = (m.checks?.items || []).find(i => i.unit === unit && i.kind === "report"); return it ? it.status : null; }
  function badge(st) { return st ? h("span", { class: "badge " + (st === "supported" ? "ok" : st === "not_supported" ? "warn" : "mute"), "data-tip": STATUS_TEXT[st] }, st === "supported" ? "in codes" : st === "not_supported" ? "not in codes" : "unchecked") : null; }
  function card(c, m) {
    if (c.type === "report") return h("div", { class: "ecard" },
      h("div", { class: "row wrap" }, acnLink(c.acn), h("span", { class: "small muted" }, [monthLabel(c.month), c.region].filter(Boolean).join(" · ")), badge(statusFor(m, String(c.acn))),
        c.score ? h("span", { class: "chip blue right" }, "similarity " + c.score.toFixed(2)) : null),
      c.label ? h("div", { class: "small", style: { margin: "3px 0" } }, "Cited for ", h("b", {}, c.label), c.axis ? h("span", { class: "muted" }, " · " + axisName(c.axis)) : null) : null,
      c.snippet ? h("div", { class: "small", style: { color: "var(--ink-2)", margin: "3px 0 6px" } }, c.snippet.slice(0, 240) + (c.snippet.length > 240 ? "…" : "")) : null, codeChips(c.human_codes, new Set(c.label ? [c.label] : [])));
    if (c.type === "graph") {
      const nodes = c.nodes.map(id => ({ id, label: nodeLabel(id), axis: id.split(":")[0] }));
      return h("div", { class: "ecard" }, h("div", { class: "small muted", style: { marginBottom: "4px" } }, "Association path, found with A* · cost " + (c.cost ?? 0).toFixed(2)),
        pathChain(nodes, c.steps.map(s => ({ cond_prob: s.cond_prob, n_acns: s.n_acns }))),
        c.steps.map((s, i) => h("div", { class: "small", style: { padding: "4px 0", borderTop: "1px solid var(--line)" } }, h("b", {}, `${s.from} → ${s.to}`), h("span", { class: "muted" }, `  ${pct(s.cond_prob)} of the ${num(s.n_acns)}+ reports with ${s.from} also carry ${s.to}. Examples: `),
          s.acns.slice(0, 3).map((a, j) => [j ? ", " : "", acnLink(a)]))),
        h("div", { class: "row", style: { marginTop: "8px" } }, h("a", { class: "btn sm", href: `#/factors/${encodeURIComponent(c.steps[0].source)}/${encodeURIComponent(c.steps.at(-1).target)}` }, "Open in Factor graph")),
        h("div", { class: "small muted", style: { marginTop: "6px" } }, c.note));
    }
    if (c.type === "forecast") {
      const probs = Object.entries(c.probabilities);
      return h("div", { class: "ecard" }, h("div", { class: "row wrap" }, h("b", {}, `${c.region} · ${catName(c.category)} · ${monthLabel(c.month)}`), h("span", { class: "chip right" }, "control models, no text signal")),
        h("div", { style: { margin: "10px 0 4px" } }, probs.map(([name, p]) => h("div", { style: { margin: "6px 0" } }, h("div", { class: "row small" }, h("span", { class: "grow" }, name), h("span", { class: "mono" }, pct(p))),
          h("div", { class: "bar" }, h("i", { style: { width: p * 100 + "%" } }), h("span", { style: { position: "absolute", left: c.base_rate_series * 100 + "%", top: 0, bottom: 0, width: "2px", background: "var(--ink)" }, "data-tip": `Base rate of this series: ${pct(c.base_rate_series)}` }))))),
        h("div", { class: "small" }, "Base rate for this series: ", h("b", {}, pct(c.base_rate_series)), ` · all series: ${pct(c.base_rate_pooled)} · what happened: `, h("span", { class: "badge " + (c.actual ? "elev" : "mute") }, c.actual ? "elevated" : "not elevated")),
        h("div", { class: "small muted", style: { marginTop: "8px" } }, c.caveat),
        h("div", { class: "row", style: { marginTop: "8px" } }, h("a", { class: "btn sm", href: `#/monitor/${encodeURIComponent(c.region)}/${c.category}` }, "Open this series in the monitor")));
    }
    return null;
  }
  function checkLine(m) {
    const s = m.checks?.summary; if (!s) return null;
    const k = s.by_kind, sup = k.report.supported + k.graph_edge.supported + k.forecast.supported, tot = k.report.n + k.graph_edge.n + k.forecast.n;
    if (!tot) return null;
    const notSup = k.report.not_supported + k.graph_edge.not_supported;
    return h("details", { style: { marginTop: "10px" } }, h("summary", { class: "small", style: { cursor: "pointer", color: "var(--muted)" } },
      `Citation check: ${sup} of ${tot} supported by the analysts' codes` + (notSup ? `, ${notSup} not in the codes` : "")),
      h("div", { class: "small muted", style: { margin: "6px 0" } }, m.checks.meaning),
      h("div", { class: "tbox" }, h("table", { class: "t" }, h("tbody", {}, m.checks.items.map(i => h("tr", {}, h("td", { class: "small" }, i.claim), h("td", {}, h("span", { class: "badge " + (i.status === "supported" ? "ok" : i.status === "not_supported" ? "warn" : "mute") }, i.status.replace("_", " "))))))))); }

  function welcome() {
    mount(log, h("div", { style: { maxWidth: "70ch" } },
      h("h2", { style: { fontSize: "17px", marginBottom: "6px" } }, "Ask about the reports"),
      h("p", { class: "muted" }, "Three kinds of question work. Every answer cites its sources, each citation is checked against the analysts' codes, and the assistant says so when it has too little to go on."),
      STARTERS.map(([g, qs]) => h("div", { style: { margin: "14px 0" } }, h("div", { class: "lab", style: { marginBottom: "6px" } }, g), h("div", { class: "codes" }, qs.map(q => h("button", { class: "chip btn-like", onclick: () => send(q) }, q))))),
      note("Answers are assembled from retrieved reports by fixed templates; nothing is generated, so it cannot invent a report number. It does not rank regions or airports, and it describes associations, never causes.", "info")));
  }
  function drawMessages(msgs) {
    if (!msgs.length) return welcome();
    mount(log, msgs.map(m => m.role === "user" ? bubbleUser(m.text) : bubbleBot(m))); log.scrollTop = log.scrollHeight;
  }
  async function refreshList() {
    try {
      const { chats } = await api.get("/chats");
      mount(list, h("div", { style: { padding: "10px" } }, h("button", { class: "btn sm", style: { width: "100%" }, onclick: () => { chatId = null; history.replaceState(null, "", "#/investigate"); welcome(); refreshList(); input.focus(); } }, "New conversation")),
        chats.length ? chats.map(c => h("a", { href: "#/investigate/" + c.id, "aria-current": String(c.id === chatId) }, c.title, h("div", { class: "tiny faint" }, c.updated.slice(0, 16)))) : h("div", { class: "small muted", style: { padding: "10px 12px" } }, "Conversations you start are kept here."));
    } catch { /* the list is a convenience; the chat still works */ }
  }
  async function send(text) {
    text = (text || input.value).trim(); if (!text || busy) return;
    busy = true; sendBtn.disabled = true; input.value = "";
    if (log.querySelector(".msg") === null) mount(log);
    const pending = h("div", { class: "msg bot muted" }, h("span", { class: "spin" }), "Reading the reports…");
    log.append(bubbleUser(text), pending); log.scrollTop = log.scrollHeight;
    try {
      const r = await whenReady(() => api.post("/chat", { message: text, chat_id: chatId }), 30);
      chatId = r.chat.id; history.replaceState(null, "", "#/investigate/" + chatId);
      pending.replaceWith(bubbleBot(r.reply)); log.scrollTop = log.scrollHeight; refreshList();
    } catch (e) { pending.replaceWith(h("div", { class: "msg bot" }, h("div", { class: "note bad" }, e.message))); }
    busy = false; sendBtn.disabled = false; input.focus();
  }
  async function saveChat() {
    if (!chatId) { toast("Ask something first.", true); return; }
    const c = await api.get("/chats/" + chatId); await saveCase("chat", c.title, { messages: c.messages });
  }
  async function removeChat() {
    if (!chatId || !(await confirmBox("Delete this conversation?", "It will be removed from this machine."))) return;
    await api.del("/chats/" + chatId); chatId = null; navigate("/investigate");
  }

  mount(root, pageHead("Assistant", "Ask in plain words. Every answer comes with its evidence.", h("button", { class: "btn", onclick: saveChat }, "Save conversation"), h("button", { class: "btn danger", onclick: removeChat }, "Delete")),
    h("div", { class: "chat" }, list, h("div", { class: "chat-main" }, log, h("div", { class: "composer" }, h("div", { class: "row" }, input, sendBtn)))));
  refreshList();
  if (chatId) {
    try { const c = await whenReady(() => api.get("/chats/" + chatId)); drawMessages(c.messages); } catch (e) { mount(log, h("div", { class: "note bad" }, e.message)); }
  } else welcome();
  const pre = sessionStorage.getItem("chat_ask");
  if (pre) { sessionStorage.removeItem("chat_ask"); send(pre); } else input.focus();
}
