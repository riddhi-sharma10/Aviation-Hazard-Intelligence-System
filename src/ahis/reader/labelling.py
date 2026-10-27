"""Phase 2 labeller: out-of-fold TF-IDF labels for the whole corpus, and the region-month share table.

Why cross-fitting (docs/PHASE2_3_PLAN.md, P1): a model that labels the reports it was trained on gives
cleaner predictions than it gives reports it has never seen. If train-period reports were labelled
in-sample and 2023+ reports out-of-sample, the predictor (Model B) would see a fake change in the
signal at the train/val boundary. So:

    train reports  -> split into K contiguous blocks of whole months; each block is labelled by a model
                      fitted on the other K-1 blocks (out-of-fold)
    val / test     -> labelled by a model fitted on all of train (what scripts/run_baselines.py does)

Every model's decision thresholds are tuned on the val split, which is never part of a fit set.
"""

from __future__ import annotations

import re
from typing import Callable

import numpy as np
import pandas as pd

from .data import AXES

# axes whose per-region-month shares go to the predictor, and the column prefix for each
SHARE_AXES = {"contributing_factor": "cf", "human_factor": "hf"}


def slug(label: str) -> str:
    """'Deviation - Altitude' -> 'deviation_altitude'. Used in share-table column names."""
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


# ---------------------------------------------------------------- folds

def month_block_folds(months: pd.Series, n_folds: int) -> np.ndarray:
    """Fold id (0..n_folds-1) per report: contiguous blocks of whole months, balanced by report count.

    A month is never split across folds, so no month appears in both the fit part and the predict
    part of the same cross-fit step.
    """
    m = months.astype(str).to_numpy()
    uniq, counts = np.unique(m, return_counts=True)          # np.unique sorts, and "YYYY-MM" sorts by time
    if n_folds < 2 or n_folds > len(uniq):
        raise ValueError(f"need 2 <= n_folds <= number of months ({len(uniq)}), got {n_folds}")
    before = np.cumsum(counts) - counts                       # reports strictly before each month
    fold_of_month = np.minimum((before * n_folds) // counts.sum(), n_folds - 1)
    # a heavy month can swallow a whole bucket; renumber so ids stay consecutive and none is empty
    _, fold_of_month = np.unique(fold_of_month, return_inverse=True)
    return fold_of_month[np.searchsorted(uniq, m)]


# ---------------------------------------------------------------- cross-fitting

Scores = dict  # axis -> (probability matrix n x L, predicted bool matrix n x L), columns = taxonomy label order


def to_full(labels: list[str], proba: np.ndarray, pred: np.ndarray, full: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Re-index one model's (labels, proba, pred) onto the full taxonomy label list (absent label = 0)."""
    P = np.zeros((proba.shape[0], len(full)))
    Y = np.zeros(P.shape, dtype=bool)
    col = {lab: j for j, lab in enumerate(full)}
    for j, lab in enumerate(labels):
        P[:, col[lab]], Y[:, col[lab]] = proba[:, j], pred[:, j]
    return P, Y


def cross_fit_scores(frame: pd.DataFrame, fit_fn: Callable[[pd.DataFrame], object],
                     label_lists: dict[str, list[str]], n_folds: int = 5) -> tuple[Scores, np.ndarray]:
    """Label every row of `frame` (columns: month, narrative, split in {train,val,test}).

    fit_fn(train_part) -> model with .score(narratives) -> {axis: (labels, proba, pred)}.
    Returns (scores aligned to frame's row order, fold id per row; -1 for val/test rows).
    """
    frame = frame.reset_index(drop=True)
    n = len(frame)
    scores: Scores = {ax: (np.zeros((n, len(label_lists[ax]))), np.zeros((n, len(label_lists[ax])), dtype=bool))
                      for ax in AXES}
    is_train = (frame["split"] == "train").to_numpy()
    fold = np.full(n, -1)
    fold[is_train] = month_block_folds(frame.loc[is_train, "month"], n_folds)

    def fill(rows: np.ndarray, model) -> None:
        if not rows.any():
            return
        out = model.score(frame.loc[rows, "narrative"].tolist())
        for ax in AXES:
            P, Y = to_full(*out[ax], label_lists[ax])
            scores[ax][0][rows], scores[ax][1][rows] = P, Y

    for k in range(n_folds):
        held = fold == k
        fill(held, fit_fn(frame[is_train & ~held]))
    fill(~is_train, fit_fn(frame[is_train]))
    return scores, fold


# ---------------------------------------------------------------- output tables

def to_long(meta: pd.DataFrame, scores: Scores, label_lists: dict[str, list[str]],
            min_prob: float = 0.05) -> pd.DataFrame:
    """One row per (report, axis, label): acn, month, region, split, axis, label, prob, predicted.

    meta has acn, month, region, split in the same row order as the scores. A row is kept if
    prob >= min_prob OR the label was predicted (the fallback 'best label' can have a tiny prob).
    """
    parts = []
    for ax in AXES:
        P, Y = scores[ax]
        r, c = np.nonzero((P >= min_prob) | Y)
        parts.append(pd.DataFrame({
            "acn": meta["acn"].to_numpy()[r], "month": meta["month"].to_numpy()[r],
            "region": meta["region"].to_numpy()[r], "split": meta["split"].to_numpy()[r],
            "axis": ax, "label": np.asarray(label_lists[ax])[c],
            "prob": np.round(P[r, c], 4), "predicted": Y[r, c].astype(int)}))
    return pd.concat(parts, ignore_index=True)


def share_columns(values: dict[str, np.ndarray], label_lists: dict[str, list[str]], prefix: str = "") -> pd.DataFrame:
    """Per-report value matrices (axis -> n x L) as columns '<prefix>cf_share_<label>' for the share axes."""
    cols = {}
    for ax, short in SHARE_AXES.items():
        for j, lab in enumerate(label_lists[ax]):
            cols[f"{prefix}{short}_share_{slug(lab)}"] = values[ax][:, j].astype(float)
    return pd.DataFrame(cols)


def region_month_shares(meta: pd.DataFrame, *value_frames: pd.DataFrame) -> pd.DataFrame:
    """Mean of each value column over the reports of each (region, month), plus n_reports.

    meta has region and month, row-aligned with every value frame.
    """
    d = pd.concat([meta[["region", "month"]].reset_index(drop=True)] + [v.reset_index(drop=True) for v in value_frames],
                  axis=1)
    g = d.groupby(["region", "month"])
    out = g.mean(numeric_only=True)
    out.insert(0, "n_reports", g.size())
    return out.reset_index()


def gold_matrix(gold: list[set[str]], labels: list[str]) -> np.ndarray:
    """0/1 matrix (n x L) of gold label sets."""
    col = {lab: j for j, lab in enumerate(labels)}
    M = np.zeros((len(gold), len(labels)))
    for i, s in enumerate(gold):
        for lab in s:
            M[i, col[lab]] = 1.0
    return M


def decode(pred: np.ndarray, labels: list[str]) -> list[set[str]]:
    """Predicted bool matrix -> list of label sets."""
    arr = np.asarray(labels)
    return [set(arr[row]) for row in pred]
