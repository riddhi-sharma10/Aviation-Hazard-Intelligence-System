// A small Markdown renderer for the project documents (headings, lists, tables, code, bold, italics, links, quotes). Output is built as
// elements, never as HTML strings from the document, so a document cannot inject markup.
import { h } from "./lib.js";

function inline(text) {
  const out = []; let i = 0;
  const re = /(`[^`]+`)|(\*\*[^*]+\*\*)|(\*[^*\s][^*]*\*)|(\[[^\]]+\]\([^)]+\))/g; let m;
  while ((m = re.exec(text))) {
    if (m.index > i) out.push(text.slice(i, m.index));
    const t = m[0];
    if (m[1]) out.push(h("code", {}, t.slice(1, -1)));
    else if (m[2]) out.push(h("strong", {}, t.slice(2, -2)));
    else if (m[3]) out.push(h("em", {}, t.slice(1, -1)));
    else { const [, label, href] = /\[([^\]]+)\]\(([^)]+)\)/.exec(t); out.push(/^https?:/.test(href) ? h("a", { href, target: "_blank", rel: "noopener" }, label) : h("span", {}, label)); }
    i = m.index + t.length;
  }
  if (i < text.length) out.push(text.slice(i));
  return out;
}

export function renderMarkdown(src) {
  const lines = src.replace(/\r/g, "").split("\n"), root = h("div", { class: "md" });
  let i = 0;
  while (i < lines.length) {
    const ln = lines[i];
    if (!ln.trim()) { i++; continue; }
    let m;
    if ((m = /^(#{1,4})\s+(.*)$/.exec(ln))) { root.append(h("h" + Math.min(m[1].length, 4), {}, inline(m[2]))); i++; continue; }
    if (ln.startsWith("```")) { const buf = []; i++; while (i < lines.length && !lines[i].startsWith("```")) buf.push(lines[i++]); i++; root.append(h("pre", {}, h("code", {}, buf.join("\n")))); continue; }
    if (ln.startsWith("|") && lines[i + 1] && /^\|[\s:|-]+\|?\s*$/.test(lines[i + 1])) {
      const cells = l => l.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
      const head = cells(ln); i += 2; const rows = [];
      while (i < lines.length && lines[i].startsWith("|")) rows.push(cells(lines[i++]));
      root.append(h("table", {}, h("thead", {}, h("tr", {}, head.map(c => h("th", {}, inline(c))))), h("tbody", {}, rows.map(r => h("tr", {}, r.map(c => h("td", {}, inline(c))))))));
      continue;
    }
    if (/^\s*([-*]|\d+\.)\s+/.test(ln)) {
      const ordered = /^\s*\d+\./.test(ln), items = [];
      while (i < lines.length && /^\s*([-*]|\d+\.)\s+/.test(lines[i])) {
        let t = lines[i].replace(/^\s*([-*]|\d+\.)\s+/, ""); i++;
        while (i < lines.length && lines[i].trim() && /^\s{2,}\S/.test(lines[i]) && !/^\s*([-*]|\d+\.)\s+/.test(lines[i])) t += " " + lines[i++].trim();
        items.push(h("li", {}, inline(t)));
      }
      root.append(h(ordered ? "ol" : "ul", {}, items)); continue;
    }
    if (ln.startsWith(">")) { const buf = []; while (i < lines.length && lines[i].startsWith(">")) buf.push(lines[i++].replace(/^>\s?/, "")); root.append(h("blockquote", {}, inline(buf.join(" ")))); continue; }
    const buf = [];
    while (i < lines.length && lines[i].trim() && !/^(#{1,4}\s|```|\||>|\s*([-*]|\d+\.)\s+)/.test(lines[i])) buf.push(lines[i++]);
    root.append(h("p", {}, inline(buf.join(" "))));
  }
  return root;
}
