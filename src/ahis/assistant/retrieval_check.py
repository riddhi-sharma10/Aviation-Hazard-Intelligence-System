"""Retrieval check (Phase 5, D-29): when the query names a label, do the top-k reports carry that label?

For every (axis, label) of the graph axes the label's own name is the query, and a retrieved report counts as
right when the label is in its HUMAN ASRS codes (independent of our classifier). Next to each precision we print the
label's prevalence in the corpus: that is what random retrieval would score, so a precision close to it means the
search adds nothing for that label. Intervals are bootstrap intervals over the k retrieved reports (per label) and over
labels (macro), so the per-label ones are wide: with k = 10 they cannot be tight. Label names are crude queries
(some, like "Human Factors", say nothing); this checks the search, it is not the assistant's question set.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..asrs import taxonomy
from ..eval import metrics
from .retrieval import ReportIndex

GRAPH_AXES = ("anomaly", "contributing_factor", "human_factor")


def human_label_sets(index: ReportIndex) -> dict[str, list[set[str]]]:
    """axis -> one set of human-coded labels per indexed report (row order)."""
    out: dict[str, list[set[str]]] = {a: [] for a in GRAPH_AXES}
    for text in index.meta["human_codes"]:
        codes = json.loads(text or "{}")
        for a in GRAPH_AXES:
            out[a].append(set(codes.get(a, [])))
    return out


def precision_at_k(index: ReportIndex, encoder, k: int = 10, n_boot: int = 1000, seed: int = 0,
                   tax: dict | None = None) -> pd.DataFrame:
    """One row per (axis, label): n_reports, prevalence, precision_at_k with a 95% interval, lift."""
    tax = tax or taxonomy.load_taxonomy()
    human = human_label_sets(index)
    row_of = {a: i for i, a in enumerate(index.meta["acn"])}
    rows = []
    for axis in GRAPH_AXES:
        for label in taxonomy.axis_labels(axis, tax):
            has = np.array([label in s for s in human[axis]])
            n = int(has.sum())
            if n == 0:
                continue                       # no report carries this label, so precision is undefined
            q = np.asarray(encoder([label]), dtype=np.float32)[0]
            hits = index.search_vector(q, k=k)
            right = np.array([float(has[row_of[h.acn]]) for h in hits])
            ci = metrics.bootstrap_ci(right, n_boot=n_boot, seed=seed)
            prev = n / len(index)
            rows.append({"axis": axis, "label": label, "n_reports": n, "prevalence": prev,
                         "precision_at_k": ci["mean"], "lo": ci["lo"], "hi": ci["hi"],
                         "lift": ci["mean"] / prev})
    return pd.DataFrame(rows)


def summarise(table: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """Macro figures over labels, with a bootstrap interval over labels."""
    p = metrics.bootstrap_ci(table["precision_at_k"].to_numpy(), n_boot=n_boot, seed=seed)
    return {"n_labels": int(len(table)), "macro_precision": p["mean"], "lo": p["lo"], "hi": p["hi"],
            "macro_prevalence": float(table["prevalence"].mean()),
            "labels_above_prevalence": int((table["precision_at_k"] > table["prevalence"]).sum())}
