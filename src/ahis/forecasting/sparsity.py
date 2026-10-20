"""Phase 0 feasibility check: are there enough reports per airport-month to forecast at all?

This is the go/no-go for the whole forecasting design (docs/PHASE0_CHECKLIST.md). It counts
reports per airport x hazard category x month (with empty months filled with 0), applies the
elevated-month definition from target.py, and checks the result against the thresholds in
configs/project.yaml.
"""

from __future__ import annotations

import pandas as pd

from .target import complete_month_grid, elevated_flags


def monthly_counts(df: pd.DataFrame, categories: list[str], start: str, end: str,
                   airports: list[str] | None = None, top_n: int | None = 50,
                   group_by_region: bool = False) -> pd.DataFrame:
    """Wide table: rows = months, columns = MultiIndex (airport, category), values = report counts.

    Only reports with a resolved airport are used. A report counts toward every hazard category
    it maps to. group_by_region=True pools airports into FAA regions (D-4 override, 2026-10-19)
    instead of keeping one series per airport - see airports.faa_region.
    """
    d = df[df["airport_resolved"] & (df["month"] >= start) & (df["month"] <= end)].copy()
    if group_by_region:
        from ..data import airports as _airports
        d["airport"] = d["airport"].map(_airports.faa_region)
    elif airports:
        d = d[d["airport"].isin(airports)]
    elif top_n:
        keep = d["airport"].value_counts().head(top_n).index
        d = d[d["airport"].isin(keep)]
    d = d[["airport", "month", "hazard_categories"]].explode("hazard_categories")
    d = d[d["hazard_categories"].isin(categories)]

    months = complete_month_grid(start, end)
    airport_list = sorted(d["airport"].unique()) if len(d) else []
    cols = pd.MultiIndex.from_product([airport_list, categories], names=["airport", "category"])
    wide = pd.DataFrame(0, index=months, columns=cols, dtype=float)
    if len(d):
        g = d.groupby(["airport", "hazard_categories", "month"]).size()
        for (ap, cat, m), n in g.items():
            wide.loc[pd.Period(m, "M"), (ap, cat)] = float(n)
    return wide


def series_summary(wide: pd.DataFrame, target_cfg: dict, test_start: str) -> pd.DataFrame:
    """One row per airport x category series."""
    flags = elevated_flags(wide, window=target_cfg["window_months"], k_sd=target_cfg["k_sd"],
                           min_trailing_mean=target_cfg["min_trailing_mean"])
    test_mask = wide.index >= pd.Period(test_start, "M")
    rows = []
    for col in wide.columns:
        counts, fl = wide[col], flags[col]
        rows.append({
            "airport": col[0], "category": col[1],
            "total_reports": int(counts.sum()),
            "mean_per_month": float(counts.mean()),
            "share_months_nonzero": float((counts > 0).mean()),
            "defined_months": int(fl.notna().sum()),
            "elevated_rate": float(fl.mean()) if fl.notna().any() else float("nan"),
            "test_defined": int(fl[test_mask].notna().sum()),
            "test_positives": int(fl[test_mask].sum()) if fl[test_mask].notna().any() else 0,
        })
    return pd.DataFrame(rows)


def evaluate_feasibility(summary: pd.DataFrame, th: dict) -> dict:
    """Apply the go/no-go thresholds. Returns a dict with the verdict and the numbers behind it."""
    viable = summary[(summary["mean_per_month"] >= th["min_mean_reports_per_month"])
                     & (summary["defined_months"] >= th["min_defined_months"])]
    n_series = len(viable)
    n_airports = viable["airport"].nunique() if n_series else 0
    positives = int(viable["test_positives"].sum()) if n_series else 0
    checks = {
        "viable_series": (n_series, th["min_viable_series"], n_series >= th["min_viable_series"]),
        "viable_airports": (n_airports, th["min_viable_airports"], n_airports >= th["min_viable_airports"]),
        "pooled_test_positives": (positives, th["min_pooled_test_positives"], positives >= th["min_pooled_test_positives"]),
    }
    go = all(c[2] for c in checks.values())
    return {"verdict": "GO" if go else "NO-GO", "checks": checks, "viable": viable}


NO_GO_ADVICE = [
    "Keep only the 3-5 hazard categories with the most viable series (drop the rest).",
    "Pool similar categories (e.g. merge altitude/speed/track deviations - already done - or add procedural deviations).",
    "Pool airports into regions or a 'large hub' group instead of one series per airport.",
    "Lengthen the date range (more years) if the export allows it.",
    "Lower a threshold only with a written reason in docs/decisions.md - a lower bar means noisier results.",
]


def coverage_stats(df: pd.DataFrame) -> dict:
    """How many reports can be used at all for the airport-level forecast?"""
    n = len(df)
    resolved = int(df["airport_resolved"].sum())
    with_cat = int((df["hazard_categories"].map(len) > 0).sum())
    return {
        "reports": n,
        "airport_resolved": resolved,
        "airport_resolved_share": resolved / n if n else float("nan"),
        "with_hazard_category": with_cat,
        "with_hazard_category_share": with_cat / n if n else float("nan"),
    }
