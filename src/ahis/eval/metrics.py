"""Metrics used across the project.

* multilabel_prf      - extraction accuracy against ASRS gold labels (Phase 1).
* item_f1             - per-report F1, so a paired bootstrap can compare two extractors.
* bootstrap_ci / paired_bootstrap_diff - uncertainty for any per-item or per-month score.
* bootstrap_prf_ci / paired_bootstrap_prf - CIs for micro/macro F1 by resampling reports (Phase 1 table).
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


def _binarize(sets: Sequence[Iterable[str]], labels: Sequence[str]) -> np.ndarray:
    idx = {lab: j for j, lab in enumerate(labels)}
    m = np.zeros((len(sets), len(labels)), dtype=bool)
    for i, s in enumerate(sets):
        for lab in s:
            if lab in idx:
                m[i, idx[lab]] = True
    return m


def _f1_from_counts(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, support: np.ndarray) -> tuple:
    """Micro F1 and macro F1 (over labels with gold support) for each bootstrap row."""
    def f1(t, p, n):
        denom = 2 * t + p + n
        return np.divide(2 * t, denom, out=np.zeros_like(t, dtype=float), where=denom > 0)
    micro = f1(tp.sum(-1), fp.sum(-1), fn.sum(-1))
    per = f1(tp, fp, fn)
    has = support > 0
    macro = np.divide((per * has).sum(-1), has.sum(-1), out=np.zeros(per.shape[:-1]), where=has.sum(-1) > 0)
    return micro, macro


def _resample_weights(n: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) matrix of how many times each report is drawn in each bootstrap sample."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    w = np.zeros((n_boot, n))
    np.add.at(w, (np.arange(n_boot)[:, None], idx), 1)
    return w


def _boot_counts(w: np.ndarray, t: np.ndarray, p: np.ndarray):
    tp, fp, fn = (t & p).astype(float), (~t & p).astype(float), (t & ~p).astype(float)
    return w @ tp, w @ fp, w @ fn, w @ t.astype(float)


def bootstrap_prf_ci(y_true: Sequence[Iterable[str]], y_pred: Sequence[Iterable[str]], labels: Sequence[str],
                     n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Micro and macro F1 with CIs from resampling REPORTS (not labels).

    macro averages over labels that have gold support in each resample (macro_supported).
    """
    labels = list(labels)
    t, p = _binarize(y_true, labels), _binarize(y_pred, labels)
    point_micro, point_macro = _f1_from_counts(*(x[None, :] for x in (
        (t & p).sum(0), (~t & p).sum(0), (t & ~p).sum(0), t.sum(0))))
    w = _resample_weights(len(t), n_boot, seed)
    tp, fp, fn, sup = _boot_counts(w, t, p)
    micro, macro = _f1_from_counts(tp, fp, fn, sup)
    q = lambda a: (float(np.quantile(a, alpha / 2)), float(np.quantile(a, 1 - alpha / 2)))
    return {"micro_f1": float(point_micro[0]), "micro_ci": q(micro),
            "macro_f1": float(point_macro[0]), "macro_ci": q(macro)}


def paired_bootstrap_prf(y_true: Sequence[Iterable[str]], pred_a: Sequence[Iterable[str]],
                         pred_b: Sequence[Iterable[str]], labels: Sequence[str], n_boot: int = 1000,
                         alpha: float = 0.05, seed: int = 0) -> dict:
    """Difference (A - B) in micro and macro F1 on the same resampled reports."""
    labels = list(labels)
    t = _binarize(y_true, labels)
    a, b = _binarize(pred_a, labels), _binarize(pred_b, labels)
    w = _resample_weights(len(t), n_boot, seed)
    mi_a, ma_a = _f1_from_counts(*_boot_counts(w, t, a))
    mi_b, ma_b = _f1_from_counts(*_boot_counts(w, t, b))
    out = {}
    for name, d in (("micro", mi_a - mi_b), ("macro", ma_a - ma_b)):
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        out[name] = {"mean_diff": float(d.mean()), "lo": float(np.quantile(d, alpha / 2)),
                     "hi": float(np.quantile(d, 1 - alpha / 2)), "p_two_sided": float(min(1.0, p))}
    return out


def pr_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y_true, y_score))


def brier(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    from sklearn.metrics import brier_score_loss
    return float(brier_score_loss(y_true, y_prob))
