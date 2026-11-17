import { h, api, mount, pageHead } from "../lib.js";

const UNLOCKS = {
  store: "Opening any cited report", monitor: "Monitor and the desk watchlist", state: "Saved cases and conversations", graph: "Factor graph and association answers",
  forecast: "Stored forecast rows in the assistant", reader: "Labelling new text: Analyse a report and Your data", index: "Finding similar reports", encoder: "Understanding a question or narrative for search",
  chat: "The assistant", analyzer: "Analyse a report", planner: "Prioritise", evidence: "Evidence and method comparison",
};
const ORDER = ["store", "monitor", "state", "graph", "forecast", "reader", "index", "encoder", "chat", "analyzer", "planner", "evidence"];

export async function statusPage(root) {
  let stop = false;
  const body = h("div", {});
  mount(root, pageHead("System status", "Each part of the workbench loads in the background; the screens that need a part switch on when it is ready."), body);
  async function draw() {
    const s = await api.get("/status");
    mount(body,
      h("div", { class: "row wrap", style: { marginBottom: "14px" } }, h("span", { class: "dot " + (s.loading ? "load" : "ok") }), h("b", {}, s.loading ? `Loading: ${s.ready} of ${s.total} parts ready` : `${s.ready} of ${s.total} parts ready`),
        h("span", { class: "muted small" }, `up for ${s.uptime_s} s`)),
      h("div", { class: "tbox" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "Part"), h("th", {}, "State"), h("th", {}, "Switches on"), h("th", {}, "Detail"))),
        h("tbody", {}, ORDER.map(k => { const p = s.parts[k]; if (!p) return null;
          return h("tr", {}, h("td", {}, p.label), h("td", { class: "nowrap" }, h("span", { class: "dot " + ({ ready: "ok", loading: "load", missing: "warn", error: "bad" }[p.state]) }), p.state, p.seconds ? h("span", { class: "faint small" }, ` ${p.seconds}s`) : null),
            h("td", { class: "small muted" }, UNLOCKS[k]), h("td", { class: "small" }, p.message || ""));
        })))),
      h("div", { class: "note info", style: { marginTop: "16px" } }, "Everything runs on this machine. No text you paste or upload leaves it, and nothing here calls a language model or a paid service."));
  }
  const tick = async () => { while (!stop) { try { await draw(); } catch (e) { mount(body, h("div", { class: "note bad" }, e.message)); } await new Promise(r => setTimeout(r, 2500)); } };
  tick();
  return () => { stop = true; };
}
