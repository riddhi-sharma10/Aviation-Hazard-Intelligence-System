"""Data for the Reports and Reader page: one report with the reader's labels next to the analysts' codes, and the saved F1 tables.

The analysts' codes are noisy too (the hand-check found them differing from a reading of the narrative on 30% of claims), so the two
sets are compared and neither is called the truth. Reader labels are out-of-fold (D-17): the reader never saw the report in training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import mdtables

AXES = ("anomaly", "contributing_factor", "primary_problem", "human_factor")
AXIS_NAMES = {"anomaly": "Anomaly", "contributing_factor": "Contributing factors", "primary_problem": "Primary problem",
              "human_factor": "Human factors"}
F1_MD = "docs/results/phase1_f1_table.md"
SYSTEM_NAMES = {"tfidf_logreg": "TF-IDF + logistic regression", "distilbert": "DistilBERT", "distilbert_512": "DistilBERT (512 tokens)",
                "keyword_rules": "Keyword rules", "prevalence": "Prevalence (no text)"}


def compare_labels(labels: pd.DataFrame, corpus, acn: str, axes: tuple[str, ...] = AXES) -> dict[str, dict]:
    """Per axis: the reader's labels, the analysts' codes, what they share and what only one of them has."""
    sub = labels[labels["acn"].astype(str) == str(acn)]
    out = {}
    for axis in axes:
        reader = set(sub[(sub["axis"] == axis) & (sub["predicted"] == 1)]["label"])
        human = corpus.codes(acn, axis) or set()
        out[axis] = {"reader": reader, "analysts": set(human), "agree": reader & human,
                     "reader_only": reader - human, "analysts_only": human - reader}
    return out


def reader_probabilities(labels: pd.DataFrame, acn: str, axis: str) -> pd.DataFrame:
    """The reader's probability for every label of one axis on one report (what sits behind the yes/no)."""
    sub = labels[(labels["acn"].astype(str) == str(acn)) & (labels["axis"] == axis)]
    return sub[["label", "prob", "predicted"]].sort_values("prob", ascending=False).reset_index(drop=True)


def sample_acns(labels: pd.DataFrame, corpus, split: str | None = "test", n: int = 12, seed: int = 7) -> list[str]:
    """A reproducible handful of real reports to pick from. ACNs starting with 9 are synthetic test data and are never offered."""
    d = labels if split is None else labels[labels["split"] == split]
    acns = sorted(a for a in d["acn"].astype(str).unique() if not a.startswith("9") and a in corpus)
    if not acns:
        return []
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(acns, size=min(n, len(acns)), replace=False).tolist())


def agreement(cmp: dict[str, dict]) -> dict[str, float | None]:
    """Jaccard overlap of the reader's labels and the analysts' codes per axis (None when both are empty)."""
    out = {}
    for axis, c in cmp.items():
        union = c["reader"] | c["analysts"]
        out[axis] = len(c["agree"]) / len(union) if union else None
    return out


def f1_long(path: str = F1_MD) -> pd.DataFrame:
    """The eval-set F1 table in long form: axis, system, micro P/R/F1 with its interval, macro F1 with its interval."""
    rows = []
    for t in mdtables.read_tables(path):
        if "system" not in t.frame.columns or "micro F1 [95% CI]" not in t.frame.columns:
            continue
        axis = t.heading.split(" (")[0].strip()
        n = t.heading.split("n=")[-1].rstrip(")") if "n=" in t.heading else ""
        for _, r in t.frame.iterrows():
            mi, mi_lo, mi_hi = mdtables.split_interval(r["micro F1 [95% CI]"])
            ma, ma_lo, ma_hi = mdtables.split_interval(r["macro F1 [95% CI]"])
            rows.append({"axis": axis, "n": n, "system": r["system"], "system_name": SYSTEM_NAMES.get(r["system"], r["system"]),
                         "micro_P": float(r["micro P"]), "micro_R": float(r["micro R"]), "micro_f1": mi, "micro_lo": mi_lo,
                         "micro_hi": mi_hi, "macro_f1": ma, "macro_lo": ma_lo, "macro_hi": ma_hi})
    return pd.DataFrame(rows)
