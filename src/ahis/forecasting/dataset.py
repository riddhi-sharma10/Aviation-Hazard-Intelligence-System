"""Phase 3, step 1: the (region, category, month) table the predictor is trained and scored on.

One row per viable series and month with a defined target (D-4). `count` is the report count of month t
itself: it is the thing the target is built from, so it must never be used as a feature for month t.
Features come from features.py and only look backwards (D-8).
"""

from __future__ import annotations

import pandas as pd

from . import sparsity as sp
from .target import elevated_flags


def build_counts(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Wide monthly report counts per (FAA region, category), same construction as the sparsity report."""
    start, end = cfg["data"]["date_range"]["start"], cfg["data"]["date_range"]["end"]
    cats = cfg["forecasting"]["categories"]
    return sp.monthly_counts(df, cats, start, end, group_by_region=True)


def build_dataset(wide: pd.DataFrame, cfg: dict, k_sd: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (dataset, viable). `k_sd` overrides the config value for the sensitivity run (D-4).

    A series is viable under the `sparsity:` thresholds in the config. Months whose target is undefined
    (under 12 months of history, or trailing mean below the minimum) are dropped, never filled.
    """
    tcfg = dict(cfg["forecasting"]["target"])
    if k_sd is not None:
        tcfg["k_sd"] = k_sd
    test_start = str(pd.Period(cfg["splits"]["val_end"], "M") + 1)
    summary = sp.series_summary(wide, tcfg, test_start)
    viable = sp.evaluate_feasibility(summary, cfg["sparsity"])["viable"]

    flags = elevated_flags(wide, window=tcfg["window_months"], k_sd=tcfg["k_sd"],
                           min_trailing_mean=tcfg["min_trailing_mean"])
    keep = list(zip(viable["airport"], viable["category"]))
    parts = []
    for region, category in keep:
        part = pd.DataFrame({"count": wide[(region, category)], "target": flags[(region, category)]})
        part = part.dropna(subset=["target"])
        part.insert(0, "month", part.index.astype(str))
        part.insert(0, "category", category)
        part.insert(0, "region", region)
        parts.append(part.reset_index(drop=True))
    dataset = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["region", "category", "month", "count", "target"])
    dataset["target"] = dataset["target"].astype(int)
    return dataset, viable


def base_rates(dataset: pd.DataFrame, test_start: str) -> pd.DataFrame:
    """Share of elevated months per series and pooled, for all months and for the test period."""
    d = dataset.assign(is_test=dataset["month"] >= test_start)
    per = d.groupby(["region", "category"]).agg(
        months=("target", "size"), positives=("target", "sum"), base_rate=("target", "mean"))
    test = d[d["is_test"]].groupby(["region", "category"]).agg(
        test_months=("target", "size"), test_positives=("target", "sum"))
    out = per.join(test, how="left").fillna({"test_months": 0, "test_positives": 0}).astype(
        {"test_months": int, "test_positives": int})
    pooled = pd.DataFrame(
        {"months": [len(d)], "positives": [int(d["target"].sum())], "base_rate": [d["target"].mean()],
         "test_months": [int(d["is_test"].sum())],
         "test_positives": [int(d.loc[d["is_test"], "target"].sum())]},
        index=pd.MultiIndex.from_tuples([("ALL", "ALL")], names=["region", "category"]))
    return pd.concat([out, pooled])
