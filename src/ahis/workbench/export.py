"""A saved case as one self-contained, printable HTML briefing (open it in a browser, print to PDF).

The briefing carries its own caveats: it states what the labels are, that paths are associations, and that nothing in it ranks regions
or airports. All text is escaped; the page loads nothing from the network.
"""

from __future__ import annotations

from html import escape as e

STYLE = """
:root{--ink:#17222e;--muted:#5d6975;--line:#d5d9dd;--paper:#fbfaf7;--blue:#244f78;--amber:#a9690b}
*{box-sizing:border-box}body{font:14px/1.55 "IBM Plex Sans",Segoe UI,Arial,sans-serif;color:var(--ink);background:var(--paper);margin:0;padding:32px 20px}
main{max-width:860px;margin:0 auto}h1{font-size:22px;margin:0 0 4px}h2{font-size:15px;margin:26px 0 8px;padding-bottom:4px;border-bottom:1px solid var(--line);color:var(--blue)}
.meta{color:var(--muted);font-size:12.5px}table{width:100%;border-collapse:collapse;margin:6px 0 10px;font-size:13px}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--line);vertical-align:top}th{font-weight:600;color:var(--muted);font-size:12px}
blockquote{margin:6px 0;padding:6px 12px;border-left:3px solid var(--line);color:#2b3743;white-space:pre-wrap}
.note{border-left:3px solid var(--amber);background:#f6efe2;padding:8px 12px;margin:10px 0;font-size:13px}.mono{font-family:"IBM Plex Mono",Consolas,monospace;font-size:12.5px}
mark{background:#f2dfae;padding:0 1px}footer{margin-top:34px;padding-top:10px;border-top:1px solid var(--line);color:var(--muted);font-size:12px}
@media print{body{background:#fff;padding:0}main{max-width:none}}
"""
STANDING = ("Prepared with the AHIS Workbench from NASA ASRS reports (voluntarily filed, so biased by who files and when). Labels are a classifier's reading, "
            "not analyst codes. Paths and links are associations between labels that co-occur on reports, not proof of causation. Forecasts are shown with their "
            "base rate and are only slightly better than chance. Nothing here ranks airports or regions by danger.")


def _table(head: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return ""
    th = "".join(f"<th>{e(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{body}</table>"


def _pct(x) -> str:
    return "" if x is None else f"{100 * float(x):.0f}%"


def _analysis(p: dict) -> str:
    text, r = p.get("text", ""), p.get("result", {})
    out = [f"<h2>Narrative</h2><blockquote>{e(text)}</blockquote>"]
    for w in r.get("warnings", []):
        out.append(f'<div class="note">{e(w)}</div>')
    rows = []
    for ax, items in (r.get("labels") or {}).items():
        for it in items:
            ev = it.get("evidence")
            rows.append([e(ax.replace("_", " ")), e(it["label"]) + ("" if it["predicted"] else " (possible)"), _pct(it["prob"]), e(ev["sentence"]) if ev else ""])
    out.append("<h2>Labels from the reader</h2>" + _table(["Axis", "Label", "Probability", "Supporting sentence"], rows))
    if r.get("hazard_categories"):
        out.append("<p>Hazard categories implied: " + e(", ".join(c.replace("_", " ") for c in r["hazard_categories"])) + ".</p>")
    sim = [[f'<span class="mono">{e(s["acn"])}</span>', e(s["month"]), e(s["region"]), f'{s["score"]:.2f}', e(s["snippet"][:220])] for s in r.get("similar", [])]
    out.append("<h2>Similar reports</h2>" + _table(["ACN", "Month", "Region", "Similarity", "Opening"], sim))
    rel = []
    for grp in r.get("related", []):
        for ed in grp["edges"]:
            rel.append([e(ed["from"]), e(ed["to"]), _pct(ed["cond_prob"]), str(ed["n_acns"])])
    if rel:
        out.append("<h2>Factors that appear with these labels</h2>" + _table(["Label", "Often appears with", "Share of reports", "Reports"], rel))
    st = p.get("stability")
    if st:
        rows = [[e(name), "changed" if v["any_change"] else "unchanged"] for name, v in st["variants"].items()]
        out.append("<h2>Stability of the labels</h2>" + _table(["Edit", "Labels"], rows) + f'<p class="meta">{e(st["note"])}</p>')
    return "".join(out)


def _chat(p: dict) -> str:
    out = []
    for m in p.get("messages", []):
        if m["role"] == "user":
            out.append(f"<h2>Question</h2><p>{e(m['text'])}</p>")
        else:
            out.append(f"<blockquote>{e(m['text'])}</blockquote>")
            acns = []
            for c in m.get("cards", []):
                if c.get("type") == "report":
                    acns.append(f'<span class="mono">ACN {e(str(c["acn"]))}</span> ({e(str(c.get("month", "")))}, {e(str(c.get("region", "")))})')
                elif c.get("type") == "graph":
                    acns.append("path: " + e(" → ".join(n.split(":", 1)[-1] for n in c["nodes"])))
                elif c.get("type") == "forecast":
                    acns.append(f'forecast row {e(c["region"])} / {e(c["category"])} / {e(c["month"])}')
            if acns:
                out.append('<p class="meta">Cited: ' + "; ".join(acns) + "</p>")
    return "".join(out)


def _plan(p: dict) -> str:
    plan = p.get("result", p)
    rows = [[str(i["rank"]), e(f'{i["region"]} / {i["category"].replace("_", " ")}'), e(i["month"]), str(i["n_reports"]), f'{i["excess_sd"]:.1f}',
             e(i["theme_label"].split(":", 1)[-1] if i.get("theme_label") else ""), f'{i["score"]:.2f}', e(", ".join(i["acns"][:4]))] for i in plan.get("plan", [])]
    lim = plan.get("limits", {})
    return ("<h2>Settings</h2><p>" + e(f'Planning month {plan.get("month")}; at most {lim.get("max_items")} items, {lim.get("max_per_region")} per region, '
            f'{lim.get("max_per_category")} per category, at least {lim.get("min_reports")} reports each; solver {plan.get("solver_name")}.') + "</p>"
            "<h2>Plan</h2>" + _table(["#", "Series", "Month", "Reports", "SD above", "Theme", "Score", "ACNs"], rows) +
            f'<div class="note">{e(plan.get("note", ""))}</div>')


def _series(p: dict) -> str:
    d = p.get("detail", {})
    months = d.get("months", [])[-24:]
    rows = [[e(m["month"]), "" if m["count"] is None else f'{m["count"]:.0f}', "" if m["upper"] is None else f'{m["upper"]:.1f}',
             "elevated" if m["elevated"] else ("" if m["elevated"] is None else "no"), "still filling" if m["partial"] else ""] for m in months]
    br = d.get("base_rate")
    return (f'<h2>{e(str(d.get("region")))} / {e(str(d.get("category", "")).replace("_", " "))}</h2>'
            + _table(["Month", "Reports", "Baseline limit", "Elevated", ""], rows)
            + (f"<p>Share of months elevated before the backtest period (base rate): {_pct(br)}.</p>" if br is not None else "")
            + f'<div class="note">{e(d.get("note", ""))}</div>')


RENDER = {"analysis": _analysis, "chat": _chat, "plan": _plan, "series": _series}


def render_case(case: dict) -> str:
    kind, payload = case["kind"], case.get("payload", {})
    body = RENDER.get(kind, lambda p: "")(payload)
    notes = f"<h2>Analyst notes</h2><blockquote>{e(case['notes'])}</blockquote>" if case.get("notes") else ""
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{e(case["title"])}</title><style>{STYLE}</style></head><body><main><h1>{e(case["title"])}</h1>'
            f'<div class="meta">{e(kind.title())} · saved {e(case["created"])}</div>{notes}{body}<footer>{e(STANDING)}</footer></main></body></html>')
