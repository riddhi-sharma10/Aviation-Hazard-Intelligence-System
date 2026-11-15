"""Data for the Evaluation and Robustness page: the saved Phase 4 and Phase 5 result tables, parsed rather than retyped."""

from __future__ import annotations

import re

import pandas as pd

from . import mdtables

ASSISTANT_MD = "docs/results/phase5_assistant.md"
ROBUSTNESS_MD = "docs/results/phase4_robustness.md"
AUTOENCODER_MD = "docs/results/phase4_autoencoder.md"
PLANNER_EVAL_MD = "docs/results/phase6_planner_eval.md"
PERTURBATIONS = ("reword", "entities", "typos", "all")


def assistant_measures(path: str = ASSISTANT_MD) -> pd.DataFrame:
    return mdtables.find_table(path, "Test results", must_have="measure")


def assistant_by_type(path: str = ASSISTANT_MD) -> pd.DataFrame:
    return mdtables.numeric(mdtables.find_table(path, "Test results", must_have="wrongly refused"), ["questions", "correct", "wrongly refused", "wrongly answered"])


def assistant_citations(path: str = ASSISTANT_MD) -> pd.DataFrame:
    return mdtables.find_table(path, "Test results", must_have="citations shown")


def assistant_failures(path: str = ASSISTANT_MD) -> pd.DataFrame:
    return mdtables.find_table(path, "Failures", must_have="cause")


def assistant_dev_vs_test(path: str = ASSISTANT_MD) -> pd.DataFrame:
    return mdtables.find_table(path, "Dev versus test")


def decision_score(path: str = ASSISTANT_MD) -> dict:
    """Decisions correct out of the test questions, read from the 'decision accuracy' row ('**90%** [77%, 100%] (27 of 30)')."""
    t = assistant_measures(path)
    cell = t.loc[t["measure"].str.contains("decision accuracy"), "result"].iloc[0].replace("*", "")
    m = re.search(r"\((\d+) of (\d+)\)", cell)
    iv = re.search(r"\[(\d+)%, (\d+)%\]", cell)
    pct = re.match(r"\s*(\d+)%", cell)
    if not (m and iv and pct):
        raise ValueError(f"cannot read the decision accuracy from {cell!r}")
    return {"correct": int(m.group(1)), "total": int(m.group(2)), "pct": int(pct.group(1)), "lo": int(iv.group(1)), "hi": int(iv.group(2))}


def citation_precision(path: str = ASSISTANT_MD) -> dict[str, tuple[int, int]]:
    """Per citation kind: (supported, decided) from the citation table, e.g. {'graph edges': (13, 18)}."""
    t = assistant_citations(path)
    out = {}
    for _, r in t.iterrows():
        sup, nots = int(r["supported"]), int(r["not supported"])
        out[r["citations shown"].strip()] = (sup, sup + nots)
    return out


def robustness_tables(path: str = ROBUSTNESS_MD) -> pd.DataFrame:
    """Flip rate and dF1 per edit and axis, numeric, with the intervals split."""
    rows = []
    for t in mdtables.read_tables(path):
        if t.heading.strip().lower() not in PERTURBATIONS or "flip rate [95% CI]" not in t.frame.columns:
            continue
        for _, r in t.frame.iterrows():
            fl, lo, hi = mdtables.split_interval(r["flip rate [95% CI]"])
            d, dlo, dhi = mdtables.split_interval(r["dF1 micro [95% CI]"].replace("+", ""))
            rows.append({"edit": t.heading.strip().lower(), "axis": r["axis"], "flip": fl, "flip_lo": lo, "flip_hi": hi,
                         "edits_per_report": float(r["edits / report"]), "dF1": d, "dF1_lo": dlo, "dF1_hi": dhi})
    return pd.DataFrame(rows)


def autoencoder_pooled(path: str = AUTOENCODER_MD) -> pd.DataFrame:
    t = mdtables.find_table(path, "Pooled test results", must_have="pr_auc")
    return mdtables.numeric(mdtables.expand_intervals(t, ["pr_auc", "roc_auc", "brier"]), ["n", "positives", "base_rate"])


def autoencoder_paired(path: str = AUTOENCODER_MD) -> pd.DataFrame:
    t = mdtables.find_table(path, "Paired differences", must_have="diff")
    return mdtables.numeric(t, ["diff", "lo", "hi", "p"])


def planner_solvers(path: str = PLANNER_EVAL_MD) -> pd.DataFrame:
    return mdtables.find_table(path, "Solvers", must_have="solver")


def planner_other_limits(path: str = PLANNER_EVAL_MD) -> pd.DataFrame:
    return mdtables.find_table(path, "other limits", must_have="limits")
