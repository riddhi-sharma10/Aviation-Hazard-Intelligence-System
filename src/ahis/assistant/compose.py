"""The answer builder: `answer(question) -> Answer`. The only place where evidence becomes text.

Fixed templates, one per evidence kind. Every sentence names its evidence (ACNs, the graph path, the forecast row), and an answer
with no evidence is a refusal that says why. Wording rules (docs/phase5.md):
  * "associated with", never "causes"; a graph path is an association, not a causal claim;
  * a forecast is always shown next to its base rate and the standing caveat, and series are never ranked;
  * a report answer says it rests on a subset when a region is used (only 19.4% of reports have a resolved airport).

The three evidence providers are passed in (or imported on first use) so the builder can be tested with hand-made fixtures:
  search(query, k, region, label) -> list[Evidence]           Manya, retrieval.search
  enough_evidence(hits) -> (bool, reason)                     Manya, retrieval.enough_evidence
  link(source, target) -> Evidence | None                     graph_evidence.link
  lookup(region, category, month) -> Evidence | None         Riddhi, forecast_evidence.lookup
  explain_none(region, category, month) -> str                Riddhi, forecast_evidence.explain_none
"""

from __future__ import annotations

import importlib
from typing import Callable

from .router import Route, route as route_question
from .types import Answer, Evidence

TOP_REPORTS = 5          # reports cited in a report answer
SNIPPET_CHARS = 220
REGION_NOTE = ("Only about one report in five has a resolved airport, so a region filter rests on a subset of reports.")

# Phrases that tell the user what a refusal means; the reason code is in Answer.reason.
REFUSAL_HEAD = {
    "ranking_request": "I do not rank series or regions.",
    "out_of_scope": "I cannot answer that.",
    "unknown_label": "I cannot link those: at least one is not a label in our taxonomy.",
    "no_path": "I found no association path between those two labels in the knowledge graph.",
    "no_evidence": "I did not find enough matching reports to answer that.",
    "dropped_region": "I have no forecast for that region.",
    "month_out_of_range": "I have no forecast for that month.",
    "future_month": "I have no forecast for that month.",
    "series_not_viable": "I have no forecast for that series.",
    "series_month_not_covered": "I have no forecast row for that series and month.",
    "unclear_forecast": "I need a region, a hazard category and a month to look up a forecast.",
}


def refuse(reason: str, detail: str = "") -> Answer:
    head = REFUSAL_HEAD.get(reason, "I cannot answer that.")
    return Answer(text=f"{head} {detail}".strip(), citations=[], refused=True, reason=reason)


def _providers() -> dict[str, Callable]:
    """Import the evidence providers on first use, so a missing teammate module gives a clear message."""
    out = {}
    from . import graph_evidence
    out["link"] = graph_evidence.link
    for name, mod, attr in (("search", "retrieval", "search"), ("enough_evidence", "retrieval", "enough_evidence"),
                            ("lookup", "forecast_evidence", "lookup"), ("explain_none", "forecast_evidence", "explain_none")):
        try:
            out[name] = getattr(importlib.import_module(f"{__package__}.{mod}"), attr)
        except (ImportError, AttributeError):
            pass
    return out


def _min_hits() -> int:
    """The number of reports the refusal rule asks for (configs/project.yaml, assistant.retrieval.min_hits, D-29)."""
    from ..config import load_config
    return int(load_config()["assistant"]["retrieval"]["min_hits"])


def _need(fn, name: str):
    if fn is None:
        raise RuntimeError(f"the {name} provider is not available yet (it is built by another team member); pass it to answer() "
                           "or add the module, see docs/phase5.md")
    return fn


# ---- report answers ----------------------------------------------------------------------------------------------------------

def _snippet(text: str) -> str:
    t = " ".join(str(text).split())
    return t if len(t) <= SNIPPET_CHARS else t[:SNIPPET_CHARS].rsplit(" ", 1)[0] + " ..."


def as_evidence(hit, axis: str | None = None, label: str | None = None) -> Evidence:
    """Turn one retrieval hit (retrieval.ReportHit, or anything with the same fields) into Evidence(kind="report").

    An Evidence passes through unchanged. The cited label, if the question named one, goes into the payload so the checker
    knows which claim the report is cited for.
    """
    if isinstance(hit, Evidence):
        return hit
    payload = hit.payload(axis, label) if hasattr(hit, "payload") else {"axis": axis, "label": label, "snippet": hit.snippet}
    claim = f"report mentions {label}" if label else "report matches the question"
    return Evidence(kind="report", claim=claim, acns=[str(hit.acn)], payload=payload, score=float(hit.score))


def _report_answer(rt: Route, hits: list[Evidence]) -> Answer:
    top = hits[:TOP_REPORTS]
    what = rt.label.split(":", 1)[1] if rt.label else "your question"
    where = f" in the {rt.region} region" if rt.region else ""
    lines = [f"I found {len(hits)} reports that match {what}{where}; the closest {len(top)} are listed. Each is a pilot or controller narrative "
             "from NASA ASRS, cited by its ACN."]
    for ev in top:
        acn = ev.acns[0] if ev.acns else "unknown"
        snip = _snippet(ev.payload.get("snippet", ""))
        lines.append(f"- ACN {acn} (similarity {ev.score:.2f}): {snip}" if snip else f"- ACN {acn} (similarity {ev.score:.2f})")
    if rt.label:
        lines.append("Reports were matched by text similarity. A report passes the label filter if the analysts' codes or our classifier's "
                     "predicted labels carry that label; the predicted labels are noisy against the human codes.")
    if rt.region:
        lines.append(REGION_NOTE)
    return Answer(text="\n".join(lines), citations=top, refused=False)


# ---- link answers ------------------------------------------------------------------------------------------------------------

def _link_answer(rt: Route, ev: Evidence) -> Answer:
    steps = ev.payload["steps"]
    lines = []
    if rt.reframe:
        lines.append("The data cannot show that one of these leads to the other; what it can show is how often they appear together on "
                     "the same reports.")
    first, last = steps[0]["from"], steps[-1]["to"]
    lines.append(f"{first} is associated with {last} through {len(steps)} step{'s' if len(steps) > 1 else ''} in the knowledge graph "
                 f"(path found with A*): {' -> '.join([first] + [s['to'] for s in steps])}.")
    for st in steps:
        cited = ", ".join(st["acns"][:3]) or "none listed"
        lines.append(f"- Among reports labelled {st['from']}, {st['cond_prob'] * 100:.0f}% also carry {st['to']} "
                     f"({st['n_acns']} supporting reports; for example ACN {cited}).")
    if ev.payload.get("hazard_nodes_gold"):
        lines.append("A hazard-category node on this path comes from the analysts' human codes; the other labels are classifier output.")
    lines.append(ev.payload["note"])
    return Answer(text="\n".join(lines), citations=[ev], refused=False)


# ---- forecast answers --------------------------------------------------------------------------------------------------------

def _pct(x) -> str:
    return f"{float(x) * 100:.0f}%"


def _forecast_answer(rt: Route, ev: Evidence) -> Answer:
    """Payload keys (agreed with forecast_evidence): probabilities {model: p}, actual (elevated or not), base_rate_series,
    base_rate_pooled, caveat."""
    p = ev.payload
    probs = p.get("probabilities") or {}
    base_series, base_pooled = p.get("base_rate_series"), p.get("base_rate_pooled")
    if not probs or (base_series is None and base_pooled is None) or not p.get("caveat"):
        return refuse("no_evidence", "The stored forecast row is missing its probabilities, its base rate or its caveat, so I will "
                      "not show it.")
    label = f"{rt.region}, {rt.category.replace('_', ' ')}, {rt.month}"
    shown = ", ".join(f"{m} {_pct(v)}" for m, v in probs.items())
    lines = [f"Forecast row for {label} (control models without the text signal): the models gave a probability of an elevated month of {shown}."]
    if p.get("actual") is not None:
        lines.append(f"That month was {'elevated' if p['actual'] else 'not elevated'} in the data.")
    bases = []
    if base_series is not None:
        bases.append(f"{_pct(base_series)} for this series before the test period")
    if base_pooled is not None:
        bases.append(f"{_pct(base_pooled)} across all series in the test period")
    lines.append("For comparison, the base rate of elevated months is " + " and ".join(bases) + ".")
    lines.append(p["caveat"])
    return Answer(text="\n".join(lines), citations=[ev], refused=False)


# ---- the entry point ---------------------------------------------------------------------------------------------------------

def answer(question: str, *, search: Callable | None = None, enough_evidence: Callable | None = None,
           link: Callable | None = None, lookup: Callable | None = None, explain_none: Callable | None = None,
           k: int = 10) -> Answer:
    rt = route_question(question)
    if rt.kind == "refuse":
        return refuse(rt.reason, rt.detail)
    prov = _providers() if None in (search, enough_evidence, link, lookup) else {}
    if rt.kind == "report":
        search, enough_evidence = search or prov.get("search"), enough_evidence or prov.get("enough_evidence")
        axis, lab = rt.label.split(":", 1) if rt.label else (None, None)
        search, enough_evidence = _need(search, "retrieval.search"), _need(enough_evidence, "retrieval.enough_evidence")
        region = rt.region or None
        # D-32: the similarity rule was tuned on region-filtered hits only (D-29). A label filter shrinks the pool to reports that
        # carry the label, whose best match to the question text scores lower, so the rule runs on the region-filtered hits and the
        # label is checked separately, by counting how many reports carry it.
        hits = search(question, k=k, region=region)
        ok, why = enough_evidence(hits)
        if not ok:
            return refuse("no_evidence", why)
        if lab:
            hits = search(question, k=k, region=region, label=lab)
            need = _min_hits()
            if len(hits) < need:
                return refuse("no_evidence", f"only {len(hits)} report(s) carry the label {lab}{' in this region' if region else ''}; "
                              f"at least {need} are needed")
        return _report_answer(rt, [as_evidence(h, axis, lab) for h in hits])
    if rt.kind == "link":
        ev = (link or prov["link"])(rt.source, rt.target)
        if ev is None:
            a, b = rt.source.split(":", 1)[1], rt.target.split(":", 1)[1]
            return refuse("no_path", f"{a} and {b} do not co-occur on enough reports (at least 20, and more often than chance) to form an edge.")
        return _link_answer(rt, ev)
    lookup = lookup or prov.get("lookup")
    ev = _need(lookup, "forecast_evidence.lookup")(rt.region, rt.category, rt.month)
    if ev is None:
        explain = explain_none or prov.get("explain_none")
        detail = explain(rt.region, rt.category, rt.month) if explain else ""
        return refuse("series_month_not_covered", detail or "the elevated flag is undefined for that month (fewer than 12 months of history).")
    return _forecast_answer(rt, ev)
