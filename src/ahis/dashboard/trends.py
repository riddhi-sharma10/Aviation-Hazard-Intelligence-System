"""Data for the Trends page (spec page 3): report counts per region, hazard category and month, factor shares, and a descriptive trend direction.

These are counts of FILED reports, not of incidents, and only the 19.4% of reports with a resolved airport can be placed in a region. Volume
fell sharply in 2020 and recovered only partly, so a count partly tracks filing volume. The factor shares are thin (about 6 reports per
region-month), so they are aggregated by year, weighted by the number of reports.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = ("procedural_deviation", "altitude_track_deviation", "runway_ground_safety", "airspace_atc_conflict", "equipment_problem")
NAMED_REGIONS = ("Eastern", "Great Lakes", "Northwest Mountain", "Southern", "Southwest", "Western-Pacific", "Central", "New England", "Alaskan")
FACTOR_PREFIXES = {("contributing", "reader"): "cf_share_", ("human", "reader"): "hf_share_",
                   ("contributing", "analysts"): "gold_cf_share_", ("human", "analysts"): "gold_hf_share_"}
TREND_START = "2022-01"      # after the 2020 volume drop; the default window of the trend direction


def report_category_table(clean: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per (report, hazard category) with a resolved airport in the project's date range: acn, region, month, category.
    The same table the forecast and the planner use (ahis.planner.candidates.report_table), so the counts agree with them."""
    from ..planner import candidates
    return candidates.report_table(clean, cfg)


def monthly_counts(rep: pd.DataFrame, region: str | None = None, categories=None, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Rows = months (every month between the first and last, zero filled), columns = hazard categories."""
    if rep.empty:
        return pd.DataFrame()
    d = rep if region in (None, "All regions") else rep[rep["region"] == region]
    if categories:
        d = d[d["category"].isin(categories)]
    if d.empty:
        return pd.DataFrame()
    g = d.groupby(["month", "category"])["acn"].nunique().unstack("category").fillna(0).astype(int)
    full = pd.period_range(rep["month"].min(), rep["month"].max(), freq="M").astype(str)
    g = g.reindex(full, fill_value=0).rename_axis("month")
    if start:
        g = g[g.index >= start]
    if end:
        g = g[g.index <= end]
    return g


def yearly_counts(rep: pd.DataFrame, region: str | None = None) -> pd.DataFrame:
    """Rows = categories, columns = years."""
    d = rep if region in (None, "All regions") else rep[rep["region"] == region]
    d = d.assign(year=d["month"].str[:4])
    return d.groupby(["category", "year"])["acn"].nunique().unstack("year").fillna(0).astype(int)


def region_category_matrix(rep: pd.DataFrame) -> pd.DataFrame:
    return rep.groupby(["region", "category"])["acn"].nunique().unstack("category").fillna(0).astype(int)


def resolved_share(clean: pd.DataFrame, start: str | None = None, end: str | None = None) -> tuple[float, int, int]:
    """(share, resolved, total) of reports with a resolved airport within start..end (KNOWN_LIMITATIONS 11)."""
    d = clean
    if start is not None:
        d = d[d["month"] >= start]
    if end is not None:
        d = d[d["month"] <= end]
    total, resolved = int(len(d)), int(d["airport_resolved"].astype(bool).sum())
    return (resolved / total if total else 0.0), resolved, total


def share_columns(shares: pd.DataFrame, kind: str, source: str) -> list[str]:
    """The share columns of one family: kind 'contributing' or 'human', source 'reader' (TF-IDF labels) or 'analysts' (human ASRS codes)."""
    if (kind, source) not in FACTOR_PREFIXES:
        raise ValueError(f"kind must be contributing or human and source reader or analysts, got {kind!r}, {source!r}")
    pre = FACTOR_PREFIXES[(kind, source)]
    cols = [c for c in shares.columns if c.startswith(pre)]
    return [c for c in cols if not c.startswith("gold_")] if source == "reader" else cols


def yearly_shares(shares: pd.DataFrame, kind: str, source: str, region: str | None = None, top: int = 6) -> pd.DataFrame:
    """Year x factor share of reports carrying each factor, weighted by the reports in each region-month. Long form: year, factor, share, reports."""
    cols = share_columns(shares, kind, source)
    d = shares if region in (None, "All regions") else shares[shares["region"] == region]
    d = d[d["n_reports"] > 0].copy()
    if d.empty or not cols:
        return pd.DataFrame(columns=["year", "factor", "share", "reports"])
    d["year"] = d["month"].str[:4]
    pre = FACTOR_PREFIXES[(kind, source)]
    rows = []
    for year, g in d.groupby("year"):
        w = g["n_reports"].to_numpy(dtype=float)
        for c in cols:
            rows.append({"year": year, "factor": c[len(pre):].replace("_", " "), "share": float((g[c].to_numpy() * w).sum() / w.sum()), "reports": int(w.sum())})
    out = pd.DataFrame(rows)
    keep = out.groupby("factor")["share"].mean().sort_values(ascending=False).head(top).index
    return out[out["factor"].isin(keep)].reset_index(drop=True)


def trend_direction(counts: pd.DataFrame, start: str = TREND_START) -> pd.DataFrame:
    """A descriptive straight-line trend per category from `start`: change in monthly reports per year with an approximate 95% interval
    (ordinary least squares, normal approximation). 'increasing' or 'decreasing' only if the interval excludes 0, else 'no clear direction'.

    DESCRIPTIVE ONLY: neighbouring months are not independent, so the interval is optimistic; reports are filed late, so the latest months
    are incomplete; and a trend in filed reports is not a trend in incidents."""
    rows = []
    d = counts[counts.index >= start] if len(counts) else counts
    for cat in d.columns:
        y = d[cat].to_numpy(dtype=float)
        n = len(y)
        if n < 12:
            rows.append({"category": cat, "months": n, "change_per_year": None, "lo": None, "hi": None, "direction": "too few months"})
            continue
        x = np.arange(n, dtype=float)
        xm = x - x.mean()
        slope = float((xm * (y - y.mean())).sum() / (xm ** 2).sum())
        resid = y - (y.mean() + slope * xm)
        se = float(np.sqrt((resid ** 2).sum() / (n - 2) / (xm ** 2).sum()))
        lo, hi = (slope - 1.96 * se) * 12, (slope + 1.96 * se) * 12
        direction = "increasing" if lo > 0 else "decreasing" if hi < 0 else "no clear direction"
        rows.append({"category": cat, "months": n, "change_per_year": slope * 12, "lo": lo, "hi": hi, "direction": direction})
    return pd.DataFrame(rows)
