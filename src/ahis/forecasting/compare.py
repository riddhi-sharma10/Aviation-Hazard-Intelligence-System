"""Phase 4: paired comparison of two models' test predictions (D-22).

Both models are scored on exactly the same rows. The bootstrap resamples whole test months (all series of a month
stay together), the SAME months for both models, and recomputes the pooled metric of each, so the interval is for
the difference and not for either model alone. B vs A+ and B vs A++ are the comparisons that matter; B vs A alone
proves nothing (CLAUDE.md).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..eval import metrics

KEYS = ["region", "category", "month"]
METRICS = {
    "brier": metrics.brier,
    "pr_auc": metrics.pr_auc,
    "roc_auc": lambda y, p: float(roc_auc_score(y, p)),
}
LOWER_IS_BETTER = {"brier": True, "pr_auc": False, "roc_auc": False}


def align(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """One row per (region, category, month) with both models' probabilities. Raises if the rows or labels differ."""
    m = a[KEYS + ["target", "prob"]].merge(b[KEYS + ["target", "prob"]], on=KEYS, suffixes=("_a", "_b"),
                                            validate="one_to_one")
    if len(m) != len(a) or len(m) != len(b):
        raise ValueError("the two models were not scored on the same rows")
    if not (m["target_a"] == m["target_b"]).all():
        raise ValueError("the two models disagree on the labels of the same rows")
    return m.rename(columns={"target_a": "target", "prob_a": "prob_a", "prob_b": "prob_b"}).drop(columns="target_b")


def paired_month_bootstrap(a: pd.DataFrame, b: pd.DataFrame, metric: str = "brier", n_boot: int = 1000,
                           alpha: float = 0.05, seed: int = 0) -> dict:
    """metric(a) - metric(b) on the test set, with a 95% interval and a two-sided p-value from the month bootstrap.

    For Brier a NEGATIVE difference means a is better than b; for PR-AUC and ROC-AUC a POSITIVE one does. The p-value is
    the share of resamples on the far side of zero, doubled and capped at 1: a rough guide, so read the interval.
    """
    fn = METRICS[metric]
    m = align(a, b)
    by_month = {mo: (g["target"].to_numpy(), g["prob_a"].to_numpy(), g["prob_b"].to_numpy())
                for mo, g in m.groupby("month")}
    keys = sorted(by_month)
    point = fn(m["target"].to_numpy(), m["prob_a"].to_numpy()) - fn(m["target"].to_numpy(), m["prob_b"].to_numpy())
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        y = np.concatenate([by_month[keys[i]][0] for i in pick])
        if len(np.unique(y)) < 2:
            continue
        pa = np.concatenate([by_month[keys[i]][1] for i in pick])
        pb = np.concatenate([by_month[keys[i]][2] for i in pick])
        diffs.append(fn(y, pa) - fn(y, pb))
    d = np.asarray(diffs)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"diff": float(point), "lo": float(np.quantile(d, alpha / 2)), "hi": float(np.quantile(d, 1 - alpha / 2)),
            "p_two_sided": float(min(1.0, p)), "n_rows": len(m), "n_months": len(keys), "n_boot_used": len(d)}


def verdict(res: dict, metric: str) -> str:
    """Plain-language reading of one comparison (first model minus second)."""
    if res["lo"] <= 0 <= res["hi"]:
        return "no detectable difference"
    first_better = (res["diff"] < 0) == LOWER_IS_BETTER[metric]
    return "first model better" if first_better else "second model better"


def compare_table(preds: pd.DataFrame, pairs: list[tuple[str, str, str]], model_names: list[str],
                  metrics_used: list[str], n_boot: int, seed: int = 0) -> pd.DataFrame:
    """Run every (first, second) pair of feature groups for every model family and every metric."""
    rows = []
    for model in model_names:
        sub = preds[preds["model"] == model]
        for first, second, role in pairs:
            a, b = sub[sub["group"] == first], sub[sub["group"] == second]
            for metric in metrics_used:
                r = paired_month_bootstrap(a, b, metric, n_boot, seed=seed)
                rows.append({"model": model, "comparison": f"{first} vs {second}", "role": role, "metric": metric,
                             "diff": r["diff"], "lo": r["lo"], "hi": r["hi"], "p": r["p_two_sided"],
                             "reading": verdict(r, metric), "months": r["n_months"], "rows": r["n_rows"]})
    return pd.DataFrame(rows)
