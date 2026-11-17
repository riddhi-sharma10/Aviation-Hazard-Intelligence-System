"""Data for the Evaluation and Robustness page (spec page 7): the saved Phase 4 and Phase 5 tables, parsed rather than retyped."""

from __future__ import annotations

import re

import pandas as pd

from . import mdtables as md

ASSISTANT_MD = "docs/results/phase5_assistant.md"
HANDCHECK_MD = "docs/results/phase5_handcheck.md"
ROBUSTNESS_MD = "docs/results/phase4_robustness.md"
EVIDENCE_MD = "docs/results/phase4_evidence.md"
SUMMARY_MD = "docs/results/phase4_summary.md"
PERTURBATIONS = {"reword": "Reword (plain synonyms)", "entities": "Entity swap (runway numbers, fix names)", "typos": "Typos (about 5% of longer words)",
                 "all": "All three together"}
AXES = ("anomaly", "contributing_factor", "primary_problem", "human_factor")


# ---- the assistant test ----------------------------------------------------------------------------------------------------------

def assistant_measures(path: str = ASSISTANT_MD) -> pd.DataFrame:
    return md.find_table(path, "Test results", must_have="measure")


def assistant_by_type(path: str = ASSISTANT_MD) -> pd.DataFrame:
    return md.numeric(md.find_table(path, "Test results", must_have="wrongly refused"), ["questions", "correct", "wrongly refused", "wrongly answered"])


def assistant_citations(path: str = ASSISTANT_MD) -> pd.DataFrame:
    return md.find_table(path, "Test results", must_have="citations shown")


def assistant_dev_vs_test(path: str = ASSISTANT_MD) -> pd.DataFrame:
    return md.find_table(path, "Dev versus test")


def decision_score(path: str = ASSISTANT_MD) -> dict:
    """Decisions correct out of the test questions, read from the 'decision accuracy' row ('**90%** [77%, 100%] (27 of 30)')."""
    t = assistant_measures(path)
    cell = t.loc[t["measure"].str.contains("decision accuracy"), "result"].iloc[0].replace("*", "")
    m, iv, pct = re.search(r"\((\d+) of (\d+)\)", cell), re.search(r"\[(\d+)%, (\d+)%\]", cell), re.match(r"\s*(\d+)%", cell)
    if not (m and iv and pct):
        raise ValueError(f"cannot read the decision accuracy from {cell!r}")
    return {"correct": int(m.group(1)), "total": int(m.group(2)), "pct": int(pct.group(1)), "lo": int(iv.group(1)), "hi": int(iv.group(2))}


def measure_of_n(path: str, key: str) -> tuple[int, int]:
    """'answerable questions answered' -> (17, 18): the '(x of y)' in the matching row of the test measures table."""
    t = assistant_measures(path)
    cell = t.loc[t["measure"].str.contains(key), "result"].iloc[0]
    m = re.search(r"\((\d+) of (\d+)\)", cell)
    if not m:
        raise ValueError(f"cannot read '(x of y)' from {cell!r}")
    return int(m.group(1)), int(m.group(2))


def citation_precision(path: str = ASSISTANT_MD) -> dict[str, tuple[int, int]]:
    """Per citation kind: (supported, supported + not supported), e.g. {'graph edges': (13, 18)}."""
    out = {}
    for _, r in assistant_citations(path).iterrows():
        sup, nots = int(r["supported"]), int(r["not supported"])
        out[r["citations shown"].strip()] = (sup, sup + nots)
    return out


def handcheck_agreement(path: str = HANDCHECK_MD) -> pd.DataFrame:
    return md.find_table(path, "Agreement between", must_have="measure")


def handcheck_matrix(path: str = HANDCHECK_MD) -> pd.DataFrame:
    return md.find_table(path, "Agreement between", must_have="supported")


def handcheck_by_kind(path: str = HANDCHECK_MD) -> pd.DataFrame:
    return md.numeric(md.find_table(path, "Agreement between", must_have="reader supported"), ["claims", "agree", "checker supported", "reader supported"])


# ---- robustness (the TF-IDF reader on 200 dev reports) ---------------------------------------------------------------------------

def robustness_long(path: str = ROBUSTNESS_MD) -> pd.DataFrame:
    """One row per edit type and axis: flip rate and its interval, mean label edits per report, and the change in micro F1 with its interval."""
    rows = []
    for t in md.read_tables(path):
        if t.heading not in PERTURBATIONS or "flip rate [95% CI]" not in t.frame.columns:
            continue
        for _, r in t.frame.iterrows():
            fr, flo, fhi = md.split_interval(r["flip rate [95% CI]"])
            d, dlo, dhi = md.split_interval(r["dF1 micro [95% CI]"])
            rows.append({"edit": t.heading, "edit_name": PERTURBATIONS[t.heading], "axis": r["axis"], "flip": fr, "flip_lo": flo, "flip_hi": fhi,
                         "edits_per_report": float(r["edits / report"]), "dF1": d, "dF1_lo": dlo, "dF1_hi": dhi})
    return pd.DataFrame(rows)


def robustness_changed(path: str = ROBUSTNESS_MD) -> dict[str, int]:
    """Edit type -> percent of the 200 narratives the edit actually changed."""
    out, current = {}, None
    for ln in md.read_text(path).splitlines():
        if ln.startswith("## "):
            current = ln[3:].strip()
        m = re.match(r"(\d+)% of the \d+ narratives were actually changed", ln)
        if m and current:
            out[current] = int(m.group(1))
    return out


def flip_matrix(rob: pd.DataFrame) -> pd.DataFrame:
    """Rows = axes, columns = edit types, cells = flip rate."""
    p = rob.pivot(index="axis", columns="edit", values="flip")
    return p.reindex(index=[a for a in AXES if a in p.index], columns=[c for c in PERTURBATIONS if c in p.columns])


# ---- grounding, hallucination, evidence deletion ---------------------------------------------------------------------------------

def evidence_filter_table(path: str = EVIDENCE_MD) -> pd.DataFrame:
    """Does filtering labels by the support score change micro F1? Before, after and the paired difference per axis."""
    return md.find_table(path, "Does filtering", must_have="before")


def evidence_verified_table(path: str = EVIDENCE_MD) -> pd.DataFrame:
    return md.find_table(path, "Are verified labels", must_have="axis")


def evidence_deletion_text(path: str = EVIDENCE_MD) -> str:
    return md.strip_md(md.section(md.read_text(path), "Deletion test"))


def evidence_max_f1_change(path: str = EVIDENCE_MD) -> float:
    """The largest absolute change in micro F1 from filtering by support, read from the 'difference' column."""
    t = evidence_filter_table(path)
    return float(max(abs(md.split_interval(c)[0]) for c in t["difference [95%]"]))


def llm_grounding_note() -> str:
    """The dev-set grounding result of the LLM verification pass, as the feature audit words it."""
    text = md.read_text("docs/FEATURE_AUDIT.md")
    m = re.search(r"grounding ([\d.]+)", text)
    return f"The LLM verification pass was run on the 200 dev reports only (grounding {m.group(1)}); it changed micro F1 by at most 0.01 (D-14)." if m else \
        "The LLM verification pass was run on the 200 dev reports only (D-14)."


# ---- the planner's saved evaluation ----------------------------------------------------------------------------------------------

PLANNER_EVAL_MD = "docs/results/phase6_planner_eval.md"


def planner_solvers(path: str = PLANNER_EVAL_MD) -> pd.DataFrame:
    return md.find_table(path, "Solvers", must_have="solver")


def planner_other_limits(path: str = PLANNER_EVAL_MD) -> pd.DataFrame:
    return md.find_table(path, "other limits", must_have="limits")


def planner_stability(path: str = PLANNER_EVAL_MD) -> pd.DataFrame:
    return md.find_table(path, "Stability", must_have="setting changed")


def planner_hindsight(path: str = PLANNER_EVAL_MD) -> dict:
    """(chosen elevated, chosen total, candidates elevated, candidates total) from the hindsight paragraph."""
    body = md.section(md.read_text(path), "Hindsight")
    m = re.search(r"Of the (\d+) chosen series-months, (\d+) \(([\d.]+)\) were elevated .*? of all (\d+) candidate series-months .*?, (\d+) \(([\d.]+)\)", body, re.S)
    if not m:
        raise KeyError("cannot read the hindsight paragraph")
    n_ch, k_ch, r_ch, n_all, k_all, r_all = m.groups()
    return {"chosen_total": int(n_ch), "chosen_elevated": int(k_ch), "chosen_rate": float(r_ch), "all_total": int(n_all), "all_elevated": int(k_all),
            "all_rate": float(r_all)}
