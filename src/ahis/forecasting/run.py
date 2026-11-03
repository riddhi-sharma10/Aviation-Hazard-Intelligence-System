"""Phase 3: run every (model, feature group) backtest and build the summary table. The script only calls this."""

from __future__ import annotations

import json

import pandas as pd

from . import backtest as bt


def run_backtests(frame: pd.DataFrame, groups: dict[str, list[str]], use: list[str], model_names: list[str],
                  model_cfgs: dict, first_val: str, last_val: str, first_test: str, last_test: str,
                  embargo: int, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choose hyperparameters on val, then predict the test months. Returns (predictions, chosen parameters).

    Every group sees the same rows, the same folds and the same grid, so groups differ only in their features.
    """
    preds, chosen = [], []
    for model in model_names:
        for g in use:
            best, _ = bt.select_params(frame, groups[g], model, model_cfgs[model], first_val, last_val, embargo, seed)
            chosen.append({"model": model, "group": g, "params": json.dumps(best, sort_keys=True)})
            p = bt.backtest(frame, groups[g], model, best, first_test, last_test, embargo, seed)
            preds.append(p.assign(model=model, group=g))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(chosen)


def summary_table(preds: pd.DataFrame, base: pd.DataFrame, n_boot: int, seed: int = 0) -> pd.DataFrame:
    """Pooled test metrics with month-block bootstrap intervals, plus the no-model baselines."""
    rows = []
    items = [(m, g, d, "prob") for (m, g), d in preds.groupby(["model", "group"], sort=False)]
    items += [("baseline", c, base, c) for c in ("base_rate_global", "base_rate_series", "persistence")]
    for model, group, d, col in items:
        s = bt.score(d, prob_col=col).iloc[0].to_dict()
        ci = bt.bootstrap_scores(d, prob_col=col, n_boot=n_boot, seed=seed)
        row = {"model": model, "group": group, "n": int(s["n"]), "positives": int(s["positives"]),
               "base_rate": s["base_rate"]}
        for k in ("pr_auc", "roc_auc", "brier"):
            row[k] = s[k]
            row[f"{k}_lo"], row[f"{k}_hi"] = ci[k]
        rows.append(row)
    return pd.DataFrame(rows)
