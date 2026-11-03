"""Phase 3, step 3: rolling-origin backtest, scoring and the simple baselines. Never a random split.

Each test month t is predicted by a model fitted only on months up to t-1-embargo (D-21), so the labels it learns
from were complete when the forecast would have been made. All series are pooled into one model per fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..eval import metrics
from ..eval.splits import assert_time_ordered, rolling_origin
from .models import expand_grid, make_model


def _months(frame: pd.DataFrame, last: str) -> list[str]:
    """Sorted months up to `last`. rolling_origin works on positions, so they must be consecutive."""
    ms = sorted(m for m in frame["month"].unique() if m <= last)
    ords = [pd.Period(m, "M").ordinal for m in ms]
    if any(b - a != 1 for a, b in zip(ords[:-1], ords[1:])):
        raise ValueError("months are not consecutive; rolling_origin works on positions")
    return ms


def backtest(frame: pd.DataFrame, cols: list[str], model: str, params: dict | None, first_test: str,
             last_test: str, embargo: int, seed: int = 42) -> pd.DataFrame:
    """Predicted probability for every row of every month in [first_test, last_test]."""
    ms = _months(frame, last_test)
    out = []
    for train_m, test_m in rolling_origin(ms, ms.index(first_test), horizon=1, step=1, embargo=embargo):
        assert_time_ordered(train_m, test_m)
        if pd.Period(test_m[0], "M").ordinal - pd.Period(max(train_m), "M").ordinal <= embargo:
            raise AssertionError("Leakage: the embargo is shorter than configured.")
        tr = frame[frame["month"] <= max(train_m)]
        te = frame[frame["month"] == test_m[0]]
        if tr["target"].nunique() < 2:
            prob = np.full(len(te), float(tr["target"].mean()))
        else:
            prob = make_model(model, params, seed).fit(tr[cols], tr["target"]).predict_proba(te[cols])[:, 1]
        out.append(te[["region", "category", "month", "target"]].assign(prob=prob))
    return pd.concat(out, ignore_index=True)


def select_params(frame: pd.DataFrame, cols: list[str], model: str, model_cfg: dict, first_val: str,
                  last_val: str, embargo: int, seed: int = 42) -> tuple[dict, pd.DataFrame]:
    """Pick the grid point with the lowest pooled Brier score on the val period. Test months are never touched."""
    grid, rows = expand_grid(model_cfg), []
    for params in grid:
        p = backtest(frame, cols, model, params, first_val, last_val, embargo, seed)
        rows.append({**params, "val_brier": metrics.brier(p["target"], p["prob"]),
                     "val_pr_auc": metrics.pr_auc(p["target"], p["prob"])})
    table = pd.DataFrame(rows)
    # take the winning parameters from the grid itself, not from a table row (a row would turn ints into floats)
    return grid[int(table["val_brier"].to_numpy().argmin())], table


def baseline_predictions(frame: pd.DataFrame, first_test: str, last_test: str, embargo: int) -> pd.DataFrame:
    """Three references with no model: the global and per-series training base rate, and the label that was
    already complete at forecast time (month t-1-embargo) used as the forecast."""
    ms = _months(frame, last_test)
    lookup = frame.set_index(["region", "category", "month"])["target"]
    out = []
    for train_m, test_m in rolling_origin(ms, ms.index(first_test), horizon=1, step=1, embargo=embargo):
        tr = frame[frame["month"] <= max(train_m)]
        te = frame[frame["month"] == test_m[0]][["region", "category", "month", "target"]].copy()
        series_rate = tr.groupby(["region", "category"])["target"].mean()
        te["base_rate_global"] = float(tr["target"].mean())
        te["base_rate_series"] = [series_rate.get((r, c), float(tr["target"].mean()))
                                  for r, c in zip(te["region"], te["category"])]
        last_known = str(pd.Period(test_m[0], "M") - (embargo + 1))
        te["persistence"] = [lookup.get((r, c, last_known), np.nan) for r, c in zip(te["region"], te["category"])]
        te["persistence"] = te["persistence"].fillna(te["base_rate_series"])
        out.append(te)
    return pd.concat(out, ignore_index=True)


def score(preds: pd.DataFrame, prob_col: str = "prob", by: str | list[str] | None = None) -> pd.DataFrame:
    """n, positives, base rate, PR-AUC, ROC-AUC and Brier, pooled or per group. Always shows the base rate."""
    def one(g: pd.DataFrame) -> pd.Series:
        y, p = g["target"].to_numpy(), g[prob_col].to_numpy()
        both = len(np.unique(y)) == 2
        return pd.Series({
            "n": len(g), "positives": int(y.sum()), "base_rate": float(y.mean()),
            "pr_auc": metrics.pr_auc(y, p) if both else np.nan,
            "roc_auc": float(roc_auc_score(y, p)) if both else np.nan,
            "brier": metrics.brier(y, p)})
    if by is None:
        return one(preds).to_frame().T
    return preds.groupby(by).apply(one, include_groups=False)


def bootstrap_scores(preds: pd.DataFrame, prob_col: str = "prob", n_boot: int = 1000, alpha: float = 0.05,
                     seed: int = 0) -> dict[str, tuple[float, float]]:
    """95% interval of the pooled PR-AUC, ROC-AUC and Brier from a bootstrap over whole test months (D-22).

    All series of a month stay together, because they share weather, traffic and seasonality. Resamples that
    contain only one class are skipped (they have no PR-AUC or ROC-AUC).
    """
    by_month = {m: (g["target"].to_numpy(), g[prob_col].to_numpy()) for m, g in preds.groupby("month")}
    keys = sorted(by_month)
    rng = np.random.default_rng(seed)
    vals = {"pr_auc": [], "roc_auc": [], "brier": []}
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        y = np.concatenate([by_month[keys[i]][0] for i in pick])
        p = np.concatenate([by_month[keys[i]][1] for i in pick])
        if len(np.unique(y)) < 2:
            continue
        vals["pr_auc"].append(metrics.pr_auc(y, p))
        vals["roc_auc"].append(float(roc_auc_score(y, p)))
        vals["brier"].append(metrics.brier(y, p))
    return {k: (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))) for k, v in vals.items()}
