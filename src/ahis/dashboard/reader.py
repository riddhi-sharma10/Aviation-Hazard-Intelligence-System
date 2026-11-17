"""Data for the Reports and Reader page (spec page 2).

The report viewer shows the NARRATIVE ONLY, never the synopsis (analyst-written, it leaks the codes) and never an LLM output. The reader's
labels are out-of-fold (D-17): the reader never saw that report in training. The analysts' codes are noisy too (the hand-check found them
differing from a reading of the narrative on 30% of claims), so the two sets are compared and neither is called the truth.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..asrs import taxonomy
from ..reader import data as rdata
from ..reader import evidence as ev
from ..reader import subgroups
from . import mdtables as md

AXES = tuple(rdata.AXES)
AXIS_NAMES = {"anomaly": "Anomaly", "contributing_factor": "Contributing factors", "primary_problem": "Primary problem", "human_factor": "Human factors"}
F1_MD = "docs/results/phase1_f1_table.md"
DEV_F1_MD = "docs/results/phase1_dev_f1_table.md"
ERROR_MD = "docs/results/phase1_error_analysis.md"
LLM_MD = "docs/results/phase1_llm_writeup.md"
SUBGROUP_MD = "docs/results/phase4_subgroups.md"
EVIDENCE_MD = "docs/results/phase4_evidence.md"

SYSTEM_NAMES = {"prevalence": "Prevalence (no reading)", "keyword_rules": "Keyword rules (expert-style baseline)", "tfidf_logreg": "TF-IDF + logistic regression (the reader)",
                "distilbert": "DistilBERT, first run (2 epochs, 256 tokens)", "distilbert_512": "DistilBERT, fair run (512 tokens, 4 epochs)",
                "mini_transformer_small": "From-scratch Transformer, small (128 wide, 2 layers)",
                "mini_transformer_base": "From-scratch Transformer, base (256 wide, 4 layers)"}
SYSTEM_ORDER = list(SYSTEM_NAMES)
MAX_REPORTS_SHOWN = 200


# ---- the report viewer ------------------------------------------------------------------------------------------------------------

def is_synthetic(acn: str) -> bool:
    """ACNs starting with 9 are synthetic test data and are never shown (CLAUDE.md)."""
    return str(acn).startswith("9")


def report_index(labels: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """One row per real report that has reader labels: acn, month, year, region, split, flight_phase. Synthetic ACNs are dropped."""
    base = labels.drop_duplicates("acn")[["acn", "month", "region", "split"]].copy()
    base["acn"] = base["acn"].astype(str)
    c = clean[["acn", "flight_phase"]].copy()
    c["acn"] = c["acn"].astype(str)
    c["flight_phase"] = c["flight_phase"].map(subgroups.phase_group)      # the same five groups as the bias check, so the two agree
    out = base.merge(c.drop_duplicates("acn"), on="acn", how="left")
    out["flight_phase"] = out["flight_phase"].fillna("Other or not stated")
    out["year"] = out["month"].astype(str).str[:4]
    return out[~out["acn"].map(is_synthetic)].reset_index(drop=True)


def filter_reports(index: pd.DataFrame, region: str | None = None, year: str | None = None, phase: str | None = None,
                   split: str | None = None, acn_query: str | None = None) -> pd.DataFrame:
    """Narrow the index. An empty or 'All ...' filter is ignored. `acn_query` matches the start of the ACN."""
    d = index
    if region and not region.startswith("All"):
        d = d[d["region"] == region]
    if year and not year.startswith("All"):
        d = d[d["year"] == str(year)]
    if phase and not phase.startswith("All"):
        d = d[d["flight_phase"] == phase]
    if split and not split.startswith("All"):
        d = d[d["split"] == split]
    if acn_query:
        d = d[d["acn"].str.startswith(str(acn_query).strip())]
    return d.reset_index(drop=True)


def sample_acns(index: pd.DataFrame, n: int = 12, seed: int = 7) -> list[str]:
    """A reproducible handful of real reports to pick from (test split first, because those labels are the least stale)."""
    d = index[index["split"] == "test"] if (index["split"] == "test").any() else index
    acns = sorted(d["acn"])
    if not acns:
        return []
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(acns, size=min(n, len(acns)), replace=False).tolist())


def gold_for(row, tax: dict | None = None) -> dict[str, set[str]]:
    """The analysts' codes for one clean-table row, canonicalised to taxonomy v1."""
    return rdata.gold_labels(row, tax or taxonomy.load_taxonomy())


def reader_labels(labels: pd.DataFrame, acn: str) -> dict[str, set[str]]:
    sub = labels[labels["acn"].astype(str) == str(acn)]
    return {ax: set(sub[(sub["axis"] == ax) & (sub["predicted"] == 1)]["label"]) for ax in AXES}


def compare_labels(reader: dict[str, set[str]], analysts: dict[str, set[str]]) -> dict[str, dict[str, set[str]]]:
    """Per axis: what the reader and the analysts share and what only one of them has."""
    out = {}
    for ax in AXES:
        r, a = set(reader.get(ax, ())), set(analysts.get(ax, ()))
        out[ax] = {"reader": r, "analysts": a, "agree": r & a, "reader_only": r - a, "analysts_only": a - r}
    return out


def reader_probabilities(labels: pd.DataFrame, acn: str, axis: str) -> pd.DataFrame:
    """The reader's probability for every label of one axis on one report (what sits behind the yes/no)."""
    sub = labels[(labels["acn"].astype(str) == str(acn)) & (labels["axis"] == axis)]
    return sub[["label", "prob", "predicted"]].sort_values("prob", ascending=False).reset_index(drop=True)


def agreement(cmp: dict[str, dict[str, set[str]]]) -> dict[str, float | None]:
    """Jaccard overlap of the reader's labels and the analysts' codes per axis (None when both are empty)."""
    out = {}
    for ax, c in cmp.items():
        union = c["reader"] | c["analysts"]
        out[ax] = len(c["agree"]) / len(union) if union else None
    return out


# ---- evidence quotes (D-41) ----------------------------------------------------------------------------------------------------------

def fit_reader(clean: pd.DataFrame, cfg: dict):
    """Fit the TF-IDF reader on the train split exactly as scripts/run_evidence.py does (about 1 to 3 minutes). Returns (model, evidence finder)."""
    from ..reader import baselines
    tax = taxonomy.load_taxonomy()
    tr, va, _ = rdata.split_frames(clean, cfg)
    gold_tr = [rdata.gold_labels(r, tax) for _, r in tr.iterrows()]
    gold_va = [rdata.gold_labels(r, tax) for _, r in va.iterrows()]
    label_lists = {ax: taxonomy.axis_labels(ax, tax) for ax in AXES}
    model = baselines.TfidfBaseline(seed=cfg["extraction"]["random_seed"]).fit(
        tr["narrative"].tolist(), gold_tr, va["narrative"].tolist(), gold_va, label_lists)
    return model, ev.EvidenceFinder(model)


def evidence_rows(finder, narrative: str, reader: dict[str, set[str]], analysts: dict[str, set[str]], threshold: float = 0.10) -> pd.DataFrame:
    """One row per label the reader predicts: the evidence sentence, its support score, whether it passes the threshold chosen on dev
    (docs/results/phase4_evidence.md) and whether the analysts coded that label."""
    rows = []
    for ax in AXES:
        for lab in sorted(reader.get(ax, ())):
            e = finder.find(narrative, ax, lab)
            if e is None:
                continue
            rows.append({"axis": ax, "label": lab, "sentence": e.sentence, "support": e.support, "verified": e.support >= threshold,
                         "analysts_coded_it": lab in analysts.get(ax, set()), "drop": e.drop})
    return pd.DataFrame(rows, columns=["axis", "label", "sentence", "support", "verified", "analysts_coded_it", "drop"])


def highlight_html(narrative: str, sentences: list[str]) -> str:
    """The narrative as HTML with each evidence sentence wrapped in <mark>. Text is escaped; a sentence not found verbatim is skipped."""
    import html
    spans = []
    for s in dict.fromkeys(sentences):
        i = narrative.find(s)
        if i >= 0:
            spans.append((i, i + len(s)))
    spans.sort()
    merged: list[list[int]] = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out, pos = [], 0
    for a, b in merged:
        out.append(html.escape(narrative[pos:a]))
        out.append("<mark>" + html.escape(narrative[a:b]) + "</mark>")
        pos = b
    out.append(html.escape(narrative[pos:]))
    return "".join(out)


def evidence_summary(path: str = EVIDENCE_MD) -> dict[str, str]:
    """The deletion-test and support-score sentences of phase4_evidence.md, as plain text for a caption."""
    text = md.read_text(path)
    out = {}
    m = re.search(r"removing the evidence sentence lowers the label's probability by (\d\.\d+) on average; removing one random sentence lowers it by (\d\.\d+)", text)
    if m:
        out["deletion"] = f"Removing the evidence sentence lowers a label's probability by {m.group(1)} on average, against {m.group(2)} for one random sentence."
    m = re.search(r"support score has ROC-AUC (\d\.\d+)", text)
    if m:
        out["support_auc"] = f"As a ranking of right against wrong labels the support score has ROC-AUC {m.group(1)} (0.5 = no information)."
    return out


# ---- the saved reader tables ---------------------------------------------------------------------------------------------------------

def _f1_tables(path: str, n_label: str) -> pd.DataFrame:
    rows = []
    for t in md.read_tables(path):
        f = t.frame
        if "system" not in f.columns or "micro F1 [95% CI]" not in f.columns:
            continue
        axis = t.heading.split(" (")[0].strip()
        for _, r in f.iterrows():
            mi, mi_lo, mi_hi = md.split_interval(r["micro F1 [95% CI]"])
            ma, ma_lo, ma_hi = md.split_interval(r["macro F1 [95% CI]"])
            rows.append({"axis": axis, "set": n_label, "n": t.heading.split("n=")[-1].rstrip(")") if "n=" in t.heading else "", "system": r["system"],
                         "micro_P": float(r["micro P"]), "micro_R": float(r["micro R"]), "micro_f1": mi, "micro_lo": mi_lo, "micro_hi": mi_hi,
                         "macro_f1": ma, "macro_lo": ma_lo, "macro_hi": ma_hi})
    return pd.DataFrame(rows)


def f1_eval(path: str = F1_MD) -> pd.DataFrame:
    """The eval-set F1 table (500 reports) in long form, with readable system names."""
    f = _f1_tables(path, "eval (500 reports)")
    f["system_name"] = f["system"].map(SYSTEM_NAMES).fillna(f["system"])
    return f


def llm_style(system: str) -> str | None:
    """'llm_few_shot_v1+verify@0.5__claude-code-sonnet' -> 'LLM few-shot, with verification'. None for a system that is not an LLM run."""
    m = re.match(r"llm_(zero_shot|few_shot|structured)_(v\d)(\+verify@[\d.]+)?__", system)
    if not m:
        return None
    style = {"zero_shot": "zero-shot", "few_shot": "few-shot", "structured": "structured output"}[m.group(1)]
    note = " (v2, written after seeing dev errors, not a fair test)" if m.group(2) != "v1" else ""
    return f"LLM {style}{', with verification' if m.group(3) else ', no verification'}{note}"


def f1_dev_llm(path: str = DEV_F1_MD) -> pd.DataFrame:
    """The dev-set rows (200 reports, 2023): the LLM styles with and without verification, plus TF-IDF on the same reports. Dev only."""
    f = _f1_tables(path, "dev (200 reports)")
    f["system_name"] = [llm_style(s) or SYSTEM_NAMES.get(s, s) for s in f["system"]]
    keep = f["system"].map(lambda s: llm_style(s) is not None or s == "tfidf_logreg")
    return f[keep & ~f["system"].str.contains("_v2")].reset_index(drop=True)


def comparison_table(axis: str, path: str = F1_MD) -> pd.DataFrame:
    """Readers on the eval set for one axis, in a fixed order, with micro and macro F1 and their 95% intervals as text."""
    f = f1_eval(path)
    f = f[f["axis"] == axis].copy()
    f["order"] = f["system"].map({s: i for i, s in enumerate(SYSTEM_ORDER)}).fillna(99)
    f = f.sort_values("order")
    return pd.DataFrame({"reader": f["system_name"], "micro F1": [f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in zip(f["micro_f1"], f["micro_lo"], f["micro_hi"])],
                         "macro F1": [f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in zip(f["macro_f1"], f["macro_lo"], f["macro_hi"])],
                         "micro P": f["micro_P"], "micro R": f["micro_R"]}).reset_index(drop=True)


def paired_tests(path: str = F1_MD) -> pd.DataFrame:
    """Every 'Paired bootstrap: X - Y' table: pair, axis, micro and macro difference with intervals and p values."""
    rows = []
    for t in md.read_tables(path):
        m = re.match(r"Paired bootstrap: (\S+) - (\S+)", t.heading)
        if not m or "axis" not in t.frame.columns:
            continue
        a, b = (SYSTEM_NAMES.get(x, x) for x in m.groups())
        for _, r in t.frame.iterrows():
            d, lo, hi = md.split_interval(r["micro diff [95% CI]"])
            md_, mlo, mhi = md.split_interval(r["macro diff [95% CI]"])
            ps = [c for c in t.frame.columns if c == "p"]
            rows.append({"pair": f"{a} minus {b}", "first": m.group(1), "second": m.group(2), "axis": r["axis"], "micro_diff": d, "micro_lo": lo,
                         "micro_hi": hi, "micro_p": float(r.iloc[2]) if ps else None, "macro_diff": md_, "macro_lo": mlo, "macro_hi": mhi,
                         "macro_p": float(r.iloc[4]) if ps else None})
    return pd.DataFrame(rows)


def per_class(path: str = F1_MD) -> pd.DataFrame:
    """Per-label precision, recall, F1 and support of the TF-IDF reader on the eval set, one block per axis."""
    rows = []
    for t in md.read_tables(path):
        f = t.frame
        if {"label", "f1", "support"} <= set(f.columns) and t.heading in AXES:
            g = md.numeric(f, ["precision", "recall", "f1", "support"])
            g.insert(0, "axis", t.heading)
            rows.append(g)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["axis", "label", "precision", "recall", "f1", "support"])


def error_counts(path: str = ERROR_MD) -> pd.DataFrame:
    return md.find_table(path, "What the counts say", must_have="biggest FP")


def error_causes(path: str = ERROR_MD) -> list[tuple[int, str]]:
    """The numbered causes of mistakes as (number, text with the markdown marks removed)."""
    body = md.section(md.read_text(path), "Causes of mistakes")
    return [(n, md.strip_md(t)) for n, t in md.numbered_list(body)]


def llm_writeup_sections(path: str = LLM_MD) -> dict[str, str]:
    """The bold-headed paragraphs of the LLM write-up: Question, Setup, Result, Why, Limits."""
    text = md.read_text(path)
    out = {}
    for m in re.finditer(r"\*\*([A-Za-z ]+?)\.\*\*\s*(.+?)(?=\n\n\*\*|\Z)", text, re.S):
        out[m.group(1)] = md.strip_md(m.group(2))
    return out


# ---- bias and consistency by group (D-41) ----------------------------------------------------------------------------------------

DIMENSIONS = {"Airport identified or not": "Airport identified or not", "FAA region": "FAA region", "Year": "Year of the incident",
              "Flight phase": "Flight phase", "Facility": "Kind of facility", "Narrative length": "Narrative length"}
_CELL = re.compile(r"^([\d.]+) \[([\d.]+), ([\d.]+)\] gap ([+-][\d.]+)(?: \((lower|higher)\))?$")


def parse_group_cell(cell: str) -> dict | None:
    """'0.747 [0.736, 0.758] gap -0.021 (lower)' -> f1, lo, hi, gap and the flag ('lower', 'higher' or '')."""
    m = _CELL.match(cell.strip())
    if not m:
        return None
    f1, lo, hi, gap, flag = m.groups()
    return {"f1": float(f1), "lo": float(lo), "hi": float(hi), "gap": float(gap), "flag": flag or ""}


def subgroup_table(dimension: str, path: str = SUBGROUP_MD) -> pd.DataFrame:
    """Long form: group, n, axis, micro F1 with its interval, the gap to all other reports and its flag. `dimension` is a key of DIMENSIONS."""
    heading = DIMENSIONS[dimension]
    f = None
    for t in md.read_tables(path):
        if t.heading.startswith(heading) and "group" in t.frame.columns and "anomaly" in t.frame.columns:
            f = t.frame
            break
    if f is None:
        raise KeyError(f"no group table for {dimension!r} in {path}")
    rows = []
    for _, r in f.iterrows():
        n = int(r["n"].replace(",", ""))
        for ax in AXES:
            c = parse_group_cell(r[ax])
            if c:
                rows.append({"group": r["group"], "n": n, "axis": ax, **c})
    return pd.DataFrame(rows)


def overall_f1(path: str = SUBGROUP_MD) -> dict[str, float]:
    m = re.search(r"Overall micro F1 on this split: (.+?)\.\n", md.read_text(path))
    if not m:
        raise KeyError("no overall micro F1 line in the subgroup file")
    return {k: float(v) for k, v in re.findall(r"(\w+) ([\d.]+)", m.group(1))}


def material_gaps(path: str = SUBGROUP_MD) -> pd.DataFrame:
    """The flagged cells whose gap is also at least 0.05 (the 'Material gaps' table with dimension, group, axis, direction, gap, n)."""
    f = md.find_table(path, "Material gaps", must_have="direction")
    out = f.copy()
    out["n"] = out["n"].str.replace(",", "").astype(int)
    out["gap"] = out["gap [95%]"].map(lambda s: md.split_interval(s)[0])
    out["gap_lo"] = out["gap [95%]"].map(lambda s: md.split_interval(s)[1])
    out["gap_hi"] = out["gap [95%]"].map(lambda s: md.split_interval(s)[2])
    return out.drop(columns=["gap [95%]"]).reset_index(drop=True)


def headline_gaps(path: str = SUBGROUP_MD) -> list[dict]:
    """The two gaps the spec asks the page to highlight, read from the table: primary problem on identified-airport reports against the rest,
    and human factor on the shortest narratives against the longest."""
    air = subgroup_table("Airport identified or not", path)
    ident = air[(air["axis"] == "primary_problem") & air["group"].str.startswith("airport identified")].iloc[0]
    other = air[(air["axis"] == "primary_problem") & air["group"].str.startswith("airport not identified")].iloc[0]
    ln = subgroup_table("Narrative length", path)
    short = ln[(ln["axis"] == "human_factor") & (ln["group"] == "shortest 25%")].iloc[0]
    long_ = ln[(ln["axis"] == "human_factor") & (ln["group"] == "longest 25%")].iloc[0]
    return [{"what": "Primary problem, reports with an identified airport (the ones the regional series use)", "group": float(ident["f1"]),
             "versus": float(other["f1"]), "versus_name": "reports without an identified airport"},
            {"what": "Human factor, the shortest quarter of narratives", "group": float(short["f1"]), "versus": float(long_["f1"]),
             "versus_name": "the longest quarter"}]
