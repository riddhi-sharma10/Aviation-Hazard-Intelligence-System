// Hand-drawn SVG charts: sparkline, monthly series against its limit, forecast strip, dot-and-whisker, path chain, neighbourhood map.
import { h, monthLabel, pct, num, nodeLabel, axisName } from "./lib.js";

const css = n => `var(--${n})`;
const AXIS_COLOR = { contributing_factor: "blue", human_factor: "teal", anomaly: "amber", hazard: "slate", primary_problem: "slate" };
export const axisColor = a => css(AXIS_COLOR[a] || "slate");
const line = (pts, extra = {}) => h("polyline", { points: pts.map(p => p.join(",")).join(" "), fill: "none", ...extra });
// split a series with gaps (null) into drawable runs
function runs(xs, ys) {
  const out = []; let cur = [];
  ys.forEach((y, i) => { if (y === null || y === undefined) { if (cur.length) out.push(cur); cur = []; } else cur.push([xs[i], y]); });
  if (cur.length) out.push(cur);
  return out;
}

export function sparkline(values, upper, { w = 120, hgt = 30, last = 36 } = {}) {
  const v = values.slice(-last), u = (upper || []).slice(-last);
  const mx = Math.max(1, ...v.filter(x => x !== null), ...u.filter(x => x !== null)) * 1.08;
  const xs = v.map((_, i) => 2 + i * (w - 4) / Math.max(1, v.length - 1));
  const y = d => hgt - 3 - (d / mx) * (hgt - 6);
  const svg = h("svg", { class: "chart", viewBox: `0 0 ${w} ${hgt}`, width: w, height: hgt, role: "img", "aria-label": "Monthly counts, last three years" });
  for (const r of runs(xs, u.map(x => x === null ? null : y(x)))) svg.append(line(r, { stroke: css("amber"), "stroke-width": 1, "stroke-dasharray": "3 2" }));
  svg.append(line(xs.map((x, i) => [x, y(v[i] ?? 0)]), { stroke: css("blue"), "stroke-width": 1.5, "stroke-linejoin": "round" }));
  const li = v.length - 1;
  svg.append(h("circle", { cx: xs[li], cy: y(v[li] ?? 0), r: 2.6, fill: css("blue") }));
  return svg;
}

// Monthly counts with the series' own limit (mean + 1 SD of the previous 12 months), elevated months marked, months still filling hatched.
export function seriesChart(months, { width = 920, height = 290, selected = null, onPick = null } = {}) {
  const m = { l: 40, r: 12, t: 14, b: 28 }, W = width - m.l - m.r, H = height - m.t - m.b, n = months.length;
  const mx = Math.max(2, ...months.map(d => Math.max(d.count ?? 0, d.upper ?? 0))) * 1.1;
  const X = i => m.l + (n <= 1 ? 0 : i * W / (n - 1)), Y = v => m.t + H - (v / mx) * H, step = n <= 1 ? W : W / (n - 1);
  const svg = h("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Monthly report counts against the baseline limit" });
  svg.append(h("defs", {}, h("pattern", { id: "hatch", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, h("line", { x1: 0, y1: 0, x2: 0, y2: 6, stroke: css("line-2"), "stroke-width": 2 }))));
  const grid = h("g", { class: "grid" }), ax = h("g", { class: "ax" });
  const ticks = 4; for (let t = 0; t <= ticks; t++) {
    const v = mx * t / ticks, y = Y(v);
    grid.append(h("line", { x1: m.l, x2: width - m.r, y1: y, y2: y })); ax.append(h("text", { x: m.l - 6, y: y + 3.5, "text-anchor": "end" }, String(Math.round(v))));
  }
  svg.append(grid, ax);
  const firstPartial = months.findIndex(d => d.partial);
  if (firstPartial >= 0) {
    svg.append(h("rect", { x: X(firstPartial) - step / 2, y: m.t, width: width - m.r - X(firstPartial) + step / 2, height: H, fill: "url(#hatch)", opacity: .55 }));
    svg.append(h("text", { x: width - m.r - 4, y: m.t + 11, "text-anchor": "end" }, "still filling"));
  }
  months.forEach((d, i) => { if (d.month.endsWith("-01")) { svg.append(h("line", { x1: X(i), x2: X(i), y1: m.t + H, y2: m.t + H + 4, stroke: css("line-2") })); svg.append(h("text", { x: X(i), y: height - 8, "text-anchor": "middle" }, d.month.slice(0, 4))); } });
  const xs = months.map((_, i) => X(i));
  for (const r of runs(xs, months.map(d => d.upper === null ? null : Y(d.upper)))) svg.append(line(r, { stroke: css("amber"), "stroke-width": 1.4, "stroke-dasharray": "5 3" }));
  for (const r of runs(xs, months.map(d => d.baseline_mean === null ? null : Y(d.baseline_mean)))) svg.append(line(r, { stroke: css("faint"), "stroke-width": 1, "stroke-dasharray": "1 3" }));
  svg.append(line(months.map((d, i) => [X(i), Y(d.count ?? 0)]), { stroke: css("blue"), "stroke-width": 1.7, "stroke-linejoin": "round" }));
  months.forEach((d, i) => { if (d.elevated) svg.append(h("circle", { cx: X(i), cy: Y(d.count), r: 4.2, fill: css("red"), stroke: css("raised"), "stroke-width": 1 })); });
  if (selected !== null && selected >= 0) svg.append(h("line", { x1: X(selected), x2: X(selected), y1: m.t, y2: m.t + H, stroke: css("ink"), "stroke-width": 1, opacity: .5 }),
    h("circle", { cx: X(selected), cy: Y(months[selected].count ?? 0), r: 5.5, fill: "none", stroke: css("ink"), "stroke-width": 1.5 }));
  months.forEach((d, i) => {
    const tip = `${monthLabel(d.month)}${d.partial ? " (still filling)" : ""}\nReports: ${num(d.count)}` + (d.upper !== null ? `\nLimit: ${d.upper.toFixed(1)} (mean ${d.baseline_mean.toFixed(1)})` : "\nNo baseline yet")
      + (d.elevated ? "\nAbove the limit" : "");
    svg.append(h("rect", { class: "hot", x: X(i) - step / 2, y: m.t, width: step, height: H, fill: "transparent", "data-tip": tip, onclick: onPick ? () => onPick(i) : null }));
  });
  return svg;
}

// Backtest forecasts (control models) against the base rate, with what happened.
export function forecastChart(months, baseRate, { width = 920, height = 190, selected = null, onPick = null } = {}) {
  const f = months.map((d, i) => ({ d, i })).filter(x => x.d.forecast), n = f.length;
  if (!n) { const e = h("div", { class: "muted small" }, "No forecast rows for this series."); e.names = []; return e; }
  const m = { l: 40, r: 12, t: 22, b: 26 }, W = width - m.l - m.r, H = height - m.t - m.b, X = k => m.l + (n <= 1 ? 0 : k * W / (n - 1)), Y = p => m.t + H - p * H;
  const svg = h("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Forecast probability against the base rate, with outcomes" });
  const grid = h("g", { class: "grid" }), ax = h("g", { class: "ax" });
  for (const p of [0, .25, .5, .75, 1]) { grid.append(h("line", { x1: m.l, x2: width - m.r, y1: Y(p), y2: Y(p) })); ax.append(h("text", { x: m.l - 6, y: Y(p) + 3.5, "text-anchor": "end" }, pct(p))); }
  svg.append(grid, ax);
  if (baseRate !== null && baseRate !== undefined) svg.append(h("line", { x1: m.l, x2: width - m.r, y1: Y(baseRate), y2: Y(baseRate), stroke: css("ink"), "stroke-width": 1, "stroke-dasharray": "2 3", opacity: .65 }),
    h("text", { x: width - m.r, y: Y(baseRate) - 4, "text-anchor": "end" }, `base rate ${pct(baseRate)}`));
  const names = Object.keys(f[0].d.forecast), cols = [css("blue"), css("teal")];
  names.forEach((nm, j) => svg.append(line(f.map((x, k) => [X(k), Y(x.d.forecast[nm] ?? 0)]), { stroke: cols[j % 2], "stroke-width": 1.6, "stroke-linejoin": "round", opacity: .95 })));
  f.forEach((x, k) => {
    const hit = x.d.actual === 1;
    svg.append(h("circle", { cx: X(k), cy: m.t - 9, r: 4, fill: hit ? css("red") : "none", stroke: hit ? css("red") : css("line-2"), "stroke-width": 1.4 }));
    if (selected === x.i) svg.append(h("line", { x1: X(k), x2: X(k), y1: m.t - 4, y2: m.t + H, stroke: css("ink"), opacity: .5 }));
    const step = n <= 1 ? W : W / (n - 1);
    svg.append(h("rect", { class: "hot", x: X(k) - step / 2, y: m.t - 14, width: step, height: H + 14, fill: "transparent",
      "data-tip": `${monthLabel(x.d.month)}\n` + names.map(nm => `${nm}: ${pct(x.d.forecast[nm], 0)}`).join("\n") + `\nOutcome: ${hit ? "elevated" : "not elevated"}` + (x.d.expert !== null ? `\nExpert rules: ${pct(x.d.expert, 0)}` : ""), onclick: onPick ? () => onPick(x.i) : null }));
  });
  [0, Math.floor((n - 1) / 2), n - 1].forEach(k => svg.append(h("text", { x: X(k), y: height - 8, "text-anchor": k === 0 ? "start" : k === n - 1 ? "end" : "middle" }, monthLabel(f[k].d.month))));
  svg.append(h("text", { x: m.l, y: 9 }, "outcome:"));
  svg.names = names;
  return svg;
}

// A difference with its 95% interval per row; the zero line is the point.
export function dotWhisker(rows, { width = 820, rowH = 34 } = {}) {
  const m = { l: 190, r: 24, t: 22, b: 30 }, W = width - m.l - m.r, height = m.t + m.b + rows.length * rowH;
  const lo = Math.min(0, ...rows.map(r => r.lo)), hi = Math.max(0, ...rows.map(r => r.hi)), pad = (hi - lo) * 0.08 || 0.01;
  const X = v => m.l + ((v - (lo - pad)) / ((hi + pad) - (lo - pad))) * W;
  const svg = h("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Differences with 95% intervals" });
  svg.append(h("line", { x1: X(0), x2: X(0), y1: m.t - 6, y2: height - m.b + 4, stroke: css("ink"), "stroke-width": 1.2 }));
  svg.append(h("text", { x: X(0), y: 12, "text-anchor": "middle" }, "no difference"));
  rows.forEach((r, i) => {
    const y = m.t + i * rowH + rowH / 2, color = r.lo > 0 || r.hi < 0 ? css("red") : css("blue");
    svg.append(h("text", { x: m.l - 12, y: y + 4, "text-anchor": "end", style: { fill: "var(--ink-2)", fontSize: "12.5px" } }, r.label));
    svg.append(h("line", { x1: X(r.lo), x2: X(r.hi), y1: y, y2: y, stroke: color, "stroke-width": 2 }), h("line", { x1: X(r.lo), x2: X(r.lo), y1: y - 5, y2: y + 5, stroke: color, "stroke-width": 2 }),
      h("line", { x1: X(r.hi), x2: X(r.hi), y1: y - 5, y2: y + 5, stroke: color, "stroke-width": 2 }), h("circle", { cx: X(r.diff), cy: y, r: 4.5, fill: color }));
    svg.append(h("rect", { x: m.l, y: y - rowH / 2, width: W, height: rowH, fill: "transparent", "data-tip": `${r.label}\n${r.diff >= 0 ? "+" : "−"}${Math.abs(r.diff).toFixed(4)} [${r.lo.toFixed(4)}, ${r.hi.toFixed(4)}]\n${r.reading}` }));
  });
  [lo, 0, hi].forEach(v => svg.append(h("text", { x: X(v), y: height - 10, "text-anchor": "middle" }, v.toFixed(3))));
  return svg;
}

// A path of labels, left to right, with what each step is made of.
export function pathChain(nodes, edges, { width = 920 } = {}) {
  const k = nodes.length, boxW = 168, boxH = 54, gap = k > 1 ? (width - k * boxW) / (k - 1) : 0, y0 = 30;
  const svg = h("svg", { class: "chart", viewBox: `0 0 ${width} ${boxH + 84}`, role: "img", "aria-label": "Association path between labels" });
  const defs = h("defs", {}, h("marker", { id: "arr", markerWidth: 8, markerHeight: 8, refX: 7, refY: 4, orient: "auto" }, h("path", { d: "M0,0 L8,4 L0,8 z", fill: css("ink-2") })));
  svg.append(defs);
  nodes.forEach((nd, i) => {
    const x = i * (boxW + gap);
    svg.append(h("rect", { x, y: y0, width: boxW, height: boxH, rx: 3, fill: css("raised"), stroke: axisColor(nd.axis), "stroke-width": 2 }));
    svg.append(h("text", { x: x + boxW / 2, y: y0 + 22, "text-anchor": "middle", style: { fill: "var(--ink)", fontSize: "13.5px", fontWeight: 600 } }, nd.label.length > 24 ? nd.label.slice(0, 23) + "…" : nd.label));
    svg.append(h("text", { x: x + boxW / 2, y: y0 + 40, "text-anchor": "middle" }, axisName(nd.axis)));
    svg.append(h("rect", { x, y: y0, width: boxW, height: boxH, fill: "transparent", "data-tip": `${nd.label}\n${axisName(nd.axis)}` }));
  });
  edges.forEach((e, i) => {
    const x1 = i * (boxW + gap) + boxW, x2 = (i + 1) * (boxW + gap), y = y0 + boxH / 2;
    svg.append(h("line", { x1: x1 + 2, x2: x2 - 2, y1: y, y2: y, stroke: css("ink-2"), "stroke-width": 1.6, "marker-end": "url(#arr)" }));
    svg.append(h("text", { x: (x1 + x2) / 2, y: y - 8, "text-anchor": "middle", style: { fill: "var(--ink)", fontSize: "12.5px", fontWeight: 600 } }, pct(e.cond_prob)));
    svg.append(h("text", { x: (x1 + x2) / 2, y: y + 16, "text-anchor": "middle" }, `${num(e.n_acns)} reports`));
  });
  return svg;
}

// One label in the middle, what usually comes before it on the left, what it is often found with on the right.
export function neighbourMap(centre, nodes, edges, { width = 920, onPick = null } = {}) {
  const outs = edges.filter(e => e.source === centre.id).slice(0, 8), ins = edges.filter(e => e.target === centre.id).slice(0, 8);
  const rows = Math.max(outs.length, ins.length, 1), rowH = 40, height = 34 + rows * rowH, cw = 190, nw = 210, cx = width / 2 - cw / 2;
  const svg = h("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `Labels associated with ${centre.label}` });
  const info = Object.fromEntries(nodes.map(n => [n.id, n]));
  const cy = height / 2;
  const place = (list, side) => list.map((e, i) => {
    const id = side === "out" ? e.target : e.source, y = 20 + (i + .5) * ((height - 30) / Math.max(1, list.length)) + 4;
    return { e, id, y, x: side === "out" ? width - nw : 0 };
  });
  for (const [list, side] of [[place(outs, "out"), "out"], [place(ins, "in"), "in"]]) {
    list.forEach(p => {
      const x1 = side === "out" ? cx + cw : p.x + nw, x2 = side === "out" ? p.x : cx, w = 1 + 7 * p.e.cond_prob;
      svg.append(h("path", { d: `M${x1},${cy} C${(x1 + x2) / 2},${cy} ${(x1 + x2) / 2},${p.y} ${x2},${p.y}`, fill: "none", stroke: css("line-2"), "stroke-width": w, opacity: .9 }));
      const n = info[p.id] || { label: nodeLabel(p.id), axis: "" };
      const g = h("g", { class: "hot", onclick: onPick ? () => onPick(p.id) : null, "data-tip": `${n.label}\n${pct(p.e.cond_prob)} of the reports with ${side === "out" ? centre.label : n.label} also carry ${side === "out" ? n.label : centre.label}\n${num(p.e.n_acns)} reports` });
      g.append(h("rect", { x: p.x, y: p.y - 15, width: nw, height: 30, rx: 3, fill: css("raised"), stroke: axisColor(n.axis), "stroke-width": 1.5 }),
        h("text", { x: p.x + 10, y: p.y + 4.5, style: { fill: "var(--ink)", fontSize: "12.5px" } }, n.label.length > 22 ? n.label.slice(0, 21) + "…" : n.label),
        h("text", { x: p.x + nw - 10, y: p.y + 4.5, "text-anchor": "end", style: { fontFamily: "var(--mono)", fontSize: "11.5px" } }, pct(p.e.cond_prob)));
      svg.append(g);
    });
  }
  svg.append(h("rect", { x: cx, y: cy - 24, width: cw, height: 48, rx: 3, fill: css("blue"), }),
    h("text", { x: cx + cw / 2, y: cy + 5, "text-anchor": "middle", style: { fill: "#fff", fontSize: "13.5px", fontWeight: 600 } }, centre.label.length > 22 ? centre.label.slice(0, 21) + "…" : centre.label));
  svg.append(h("text", { x: 0, y: 12 }, "often found before"), h("text", { x: width, y: 12, "text-anchor": "end" }, "often found together with"));
  return svg;
}
