"""Metrics used across the project.

* multilabel_prf      - extraction accuracy against ASRS gold labels (Phase 1).
* item_f1             - per-report F1, so a paired bootstrap can compare two extractors.
* bootstrap_ci / paired_bootstrap_diff - uncertainty for any per-item or per-month score.
* pr_auc / brier      - forecasting metrics (elevated months are the minority class).
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def multilabel_prf(y_true: Sequence[Iterable[str]], y_pred: Sequence[Iterable[str]],
                   labels: Iterable[str] | None = None) -> dict:
    """Micro / macro / per-class precision, recall, F1 for multi-label predictions.

    y_true and y_pred are lists (one entry per report) of label collections.
    macro averages over `labels` (default: every label seen in gold or predictions).
    macro_supported averages only over labels that appear in the gold labels.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    t = [set(x) for x in y_true]
    p = [set(x) for x in y_pred]
    labs = sorted(set(labels) if labels is not None else set().union(*t, *p))
    per, tp_s, fp_s, fn_s = {}, 0, 0, 0
    for lab in labs:
        tp = sum(lab in a and lab in b for a, b in zip(t, p))
        fp = sum(lab not in a and lab in b for a, b in zip(t, p))
        fn = sum(lab in a and lab not in b for a, b in zip(t, p))
        pr, rc, f1 = _prf(tp, fp, fn)
        per[lab] = {"precision": pr, "recall": rc, "f1": f1, "support": tp + fn}
        tp_s, fp_s, fn_s = tp_s + tp, fp_s + fp, fn_s + fn
    mp, mr, mf = _prf(tp_s, fp_s, fn_s)
    macro = lambda key, items: float(np.mean([v[key] for v in items])) if items else 0.0
    supported = [v for v in per.values() if v["support"] > 0]
    return {
        "n": len(t),
        "micro": {"precision": mp, "recall": mr, "f1": mf},
        "macro": {k: macro(k, list(per.values())) for k in ("precision", "recall", "f1")},
        "macro_supported": {k: macro(k, supported) for k in ("precision", "recall", "f1")},
        "per_class": per,
    }


def item_f1(true_set: Iterable[str], pred_set: Iterable[str]) -> float:
    """F1 for one report. Two empty sets count as a perfect match (1.0)."""
    a, b = set(true_set), set(pred_set)
    if not a and not b:
        return 1.0
    tp = len(a & b)
    return _prf(tp, len(b - a), len(a - b))[2]


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return {"mean": float(v.mean()), "lo": float(np.quantile(means, alpha / 2)),
            "hi": float(np.quantile(means, 1 - alpha / 2))}


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 2000,
                          alpha: float = 0.05, seed: int = 0) -> dict:
    """Bootstrap the mean of (a - b) over paired items (same reports / same test months).

    p_two_sided is the share of bootstrap means on the far side of zero, doubled and capped at 1.
    It is a rough guide; report the interval, not just the p-value.
    """
    x = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"mean_diff": float(x.mean()), "lo": float(np.quantile(means, alpha / 2)),
            "hi": float(np.quantile(means, 1 - alpha / 2)), "p_two_sided": float(min(1.0, p))}


def pr_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y_true, y_score))


def brier(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    from sklearn.metrics import brier_score_loss
    return float(brier_score_loss(y_true, y_prob))
