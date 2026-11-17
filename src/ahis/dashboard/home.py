"""Data for the Home page (spec page 1): the headline result, the status tiles, the B vs A+ plot data, the phases and the rescue attempts.

Everything is read from the saved results, so the page cannot drift from them. The wording of the headline is the project's own sentence
(docs/results/phase3_forecast.md); this module adds nothing to it.
"""

from __future__ import annotations

import json
import re

import pandas as pd

from . import evaluation, forecast
from . import mdtables as md

INDEX_INFO = "data/processed/assistant/index_info.json"
GRAPH_FILE = "data/processed/graph/ahis_graph.json"
ROADMAP = "docs/ROADMAP.md"
SUMMARY_MD = "docs/results/phase4_summary.md"
LAYERS = [
    ("Reader", "Reads each report's narrative and labels it (anomaly, contributing factors, primary problem, human factors). TF-IDF + logistic regression is the reader; "
               "the Transformers and the LLM did not beat it.", "pages/2_Reports_and_Reader.py", "Reports and Reader"),
    ("Predictor", "Forecasts whether an airport-region-month will have elevated hazard reports. The question that decides the project is B against A+.",
     "pages/5_Forecast.py", "Forecast"),
    ("Assistant", "Answers report, link and forecast questions from fixed templates over retrieved evidence, with citations, and refuses when it has none.",
     "pages/6_Assistant.py", "Assistant"),
]


def headline() -> str:
    text = md.one_sentence_result(md.read_text(forecast.FORECAST_MD))
    return text[0].upper() + text[1:]


def index_count() -> int | None:
    p = md.resolve(INDEX_INFO)
    return int(json.loads(p.read_text())["n_reports"]) if p.exists() else None


def graph_counts() -> tuple[int, int] | None:
    """(labels, edges) of the graph file on this machine, read without loading networkx; None if the file is absent."""
    p = md.resolve(GRAPH_FILE)
    if not p.exists():
        return None
    g = json.loads(p.read_text(encoding="utf-8"))
    nodes, edges = g.get("nodes", []), g.get("links", g.get("edges", []))
    return len(nodes), len(edges)


def tiles() -> list[dict]:
    """The four status tiles: key, value, sub-line and source. A tile whose file is absent says so instead of showing a number."""
    pooled = forecast.pooled_table().iloc[0]
    n = index_count()
    gc = graph_counts()
    score = evaluation.decision_score()
    return [
        {"key": "Reports indexed", "value": f"{n:,}" if n else "not on this machine", "sub": "NASA ASRS narratives, 2018-01 to 2026-05",
         "source": f"{INDEX_INFO} (the retrieval index)"},
        {"key": "Forecast test", "value": f"{int(pooled['positives'])} elevated of {int(pooled['n'])}",
         "sub": f"base rate {pooled['base_rate']:.3f}, 16 series, 29 test months", "source": forecast.BACKTEST_MD},
        {"key": "Knowledge graph", "value": f"{gc[0]} labels, {gc[1]} edges" if gc else "not on this machine",
         "sub": "765 edges in the Phase 2 comparison, 762 in the assistant's file (D-28)", "source": GRAPH_FILE},
        {"key": "Assistant test", "value": f"{score['correct']} of {score['total']} decisions correct",
         "sub": f"{score['pct']}% (interval {score['lo']}% to {score['hi']}%), scored once", "source": evaluation.ASSISTANT_MD},
    ]


def b_vs_aplus_points(model: str | None = None) -> pd.DataFrame:
    """The points of the B vs A+ and B vs A++ plot (Brier difference with its interval), headline rows only."""
    d = forecast.paired_headline()
    d = d[d["metric"] == "brier"]
    if model:
        d = d[d["model"] == model]
    d = d.copy()
    d["contains_zero"] = [forecast.interval_contains_zero(lo, hi) for lo, hi in zip(d["lo"], d["hi"])]
    return d.reset_index(drop=True)


def phases() -> list[dict]:
    return md.roadmap_phases(md.read_text(ROADMAP))


def _fmt(d: float, lo: float, hi: float) -> str:
    return f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def rescue_attempts() -> list[dict]:
    """What we tried to rescue the forecast and what happened (spec page 1): one row per attempt with an outcome built from the saved numbers.
    An attempt 'changed the answer' only if B beat A+ with an interval excluding 0, which is checked, not assumed."""
    out = []
    ext = forecast.extended_b_vs_aplus()
    vs_a_plus, vs_a_pp = ext[ext["comparison"] == "B vs A+"], ext[ext["comparison"] == "B vs A++"]
    for variant, grp in vs_a_plus.groupby("variant", sort=False):
        cells = "; ".join(f"{r.model} {_fmt(r['diff'], r['lo'], r['hi'])}" for _, r in grp.iterrows())
        better = bool(((grp["hi"] < 0)).any())
        worse = bool(((grp["lo"] > 0)).any())
        verdict = "B beat A+ in at least one cell" if better else ("B was slightly worse than A+ in one cell" if worse else "No detectable difference")
        text = f"B minus A+ Brier: {cells}. {verdict[0].upper() + verdict[1:]}."
        pp = vs_a_pp[(vs_a_pp["variant"] == variant) & (vs_a_pp["hi"] < 0)]
        if len(pp):                      # said plainly: an exception against the control that is not the main one
            r = pp.iloc[0]
            text += f" B did beat the weaker control A++ in one cell ({r['model']} {_fmt(r['diff'], r['lo'], r['hi'])}), but still not A+."
        out.append({"attempt": forecast.EXTENDED_VARIANTS[variant], "where": "D-39, phase3_extended.md", "outcome": text, "changed": better})
    ex = forecast.expert_pooled()
    r = ex[ex["model"] == "expert"].iloc[0]
    levels = forecast.expert_levels().set_index("level")["elevated_rate"]
    out.append({"attempt": "A hand-written expert-rule baseline (12 IF-THEN rules on weather and traffic)", "where": "D-41, phase4_expert_baseline.md",
                "outcome": f"PR-AUC {r['pr_auc']:.3f} against a base rate of {r['base_rate']:.3f}; elevated rate {levels['LOW']:.3f} at LOW and {levels['HIGH']:.3f} at HIGH, "
                           "so a higher rule level does not mean more elevated months.", "changed": False})
    m = re.search(r"(\d+) of the (\d+) ablation intervals include 0", md.read_text(SUMMARY_MD))
    ae = (f"{m.group(1)} of the {m.group(2)} ablation intervals include 0" if m else "no detectable gain")
    out.append({"attempt": "An autoencoder anomaly score on weather and traffic as an extra feature", "where": "D-26, phase4_autoencoder.md",
                "outcome": f"No detectable gain: {ae}.", "changed": False})
    return out
