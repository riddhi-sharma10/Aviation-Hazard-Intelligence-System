import { h, api, mount, pageHead, navigate, toast, confirmBox, openDrawer, closeDrawer, showError, whenReady } from "../lib.js";
import { loadingBlock, empty, exportCaseUrl } from "../ui.js";

const KIND = { analysis: "Analysis", chat: "Conversation", plan: "Plan", series: "Series view", upload: "Upload", note: "Note" };
const href = c => ({ analysis: "/analyse/" + c.id, plan: "/prioritise/" + c.id }[c.kind] || null);

export async function cases(root) {
  const body = h("div", {});
  mount(root, pageHead("Saved cases", "Analyses, conversations, plans and series you saved. Each can be opened again, annotated and exported as a printable briefing."), body);
  async function load() {
    mount(body, loadingBlock("Loading…"));
    let list; try { list = (await whenReady(() => api.get("/cases"))).cases; } catch (e) { return showError(body, e, load); }
    if (!list.length) return mount(body, empty("Nothing saved yet", "Use Save on an analysis, a plan, a conversation or a series and it will appear here."));
    mount(body, h("div", { class: "tbox" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "Title"), h("th", {}, "Kind"), h("th", {}, "Saved"), h("th", {}, "Notes"), h("th", {}, ""))),
      h("tbody", {}, list.map(c => h("tr", {}, h("td", {}, href(c) ? h("a", { href: "#" + href(c) }, c.title) : c.title), h("td", {}, h("span", { class: "badge blue" }, KIND[c.kind] || c.kind)), h("td", { class: "small muted nowrap" }, c.updated.slice(0, 16)),
        h("td", { class: "small muted", style: { maxWidth: "260px" } }, (c.notes || "").slice(0, 80)), h("td", { class: "nowrap right" },
          href(c) ? h("a", { class: "btn ghost sm", href: "#" + href(c) }, "Open") : null, h("a", { class: "btn ghost sm", href: exportCaseUrl(c.id), target: "_blank" }, "Briefing"), h("button", { class: "btn ghost sm", onclick: () => edit(c) }, "Edit"),
          h("button", { class: "btn ghost sm", onclick: () => remove(c) }, "Delete"))))))));
  }
  function edit(c) {
    openDrawer("Edit case", async body => {
      const title = h("input", { class: "input", value: c.title, maxlength: 140 }), notes = h("textarea", { class: "textarea", rows: 8, placeholder: "Notes appear on the printable briefing." }, c.notes || "");
      mount(body, h("div", { class: "field" }, h("label", {}, "Title"), title), h("div", { class: "field", style: { marginTop: "12px" } }, h("label", {}, "Notes"), notes),
        h("div", { class: "row", style: { marginTop: "14px" } }, h("button", { class: "btn primary", onclick: async () => { try { await api.patch("/cases/" + c.id, { title: title.value, notes: notes.value }); closeDrawer(); toast("Saved"); load(); } catch (e) { toast(e.message, true); } } }, "Save changes")));
    }, { kicker: KIND[c.kind] });
  }
  async function remove(c) { if (!(await confirmBox("Delete this case?", `“${c.title}” will be removed from this machine.`))) return; try { await api.del("/cases/" + c.id); toast("Deleted"); load(); } catch (e) { toast(e.message, true); } }
  load();
}
