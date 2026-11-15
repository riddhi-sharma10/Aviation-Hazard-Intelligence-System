"""Data for the Trends page: report counts per region, hazard category and month, and factor shares over time.

These are counts of FILED reports, not of incidents, and only the 19.4% of reports with a resolved airport can be placed in a region.
The factor shares are thin (about 6 reports per region-month), so they are aggregated by year, weighted by the number of reports.
"""

from __future__ import annotations

import pandas as pd

CATEGORIES = ("procedural_deviation", "altitude_track_deviation", "runway_ground_safety", "airspace_atc_conflict", "equipment_problem")
NAMED_REGIONS = ("Eastern", "Great Lakes", "Northwest Mountain", "Southern", "Southwest", "Western-Pacific", "Central", "New England", "Alaskan")


def monthly_counts(rep: pd.DataFrame, region: str | None = None, categories: tuple[str, ...] | list[str] | None = None) -> pd.DataFrame:
    """Rows = months (every month between the first and last, zero filled), columns = hazard categories.

    `rep` has one row per (report, hazard category): columns acn, region, category, month."""
    d = rep if region in (None, "All regions") else rep[rep["region"] == region]
    if categories:
        d = d[d["category"].isin(categories)]
    if d.empty:
        return pd.DataFrame()
    g = d.groupby(["month", "category"])["acn"].nunique().unstack("category").fillna(0).astype(int)
    full = pd.period_range(rep["month"].min(), rep["month"].max(), freq="M").astype(str)
    return g.reindex(full, fill_value=0).rename_axis("month")


def yearly_counts(rep: pd.DataFrame, region: str | None = None) -> pd.DataFrame:
    """Rows = categories, columns = years."""
    d = rep if region in (None, "All regions") else rep[rep["region"] == region]
    d = d.assign(year=d["month"].str[:4])
    return d.groupby(["category", "year"])["acn"].nunique().unstack("year").fillna(0).astype(int)


def region_category_matrix(rep: pd.DataFrame) -> pd.DataFrame:
    """Rows = regions, columns = categories, whole period."""
    return rep.groupby(["region", "category"])["acn"].nunique().unstack("category").fillna(0).astype(int)


def resolved_share(clean: pd.DataFrame, start: str | None = None, end: str | None = None) -> tuple[float, int, int]:
    """(share, resolved, total) of reports with a resolved airport, within the months start..end (the project's date range).

    This is the subset every regional view rests on (KNOWN_LIMITATIONS 11: 8,864 of 45,725 = 19.4%)."""
    d = clean
    if start is not None:
        d = d[d["month"] >= start]
    if end is not None:
        d = d[d["month"] <= end]
    total = int(len(d))
    resolved = int(d["airport_resolved"].sum())
    return (resolved / total if total else 0.0), resolved, total


FACTOR_PREFIXES = {
    ("contributing", "reader"): "cf_share_", ("human", "reader"): "hf_share_",
    ("contributing", "analysts"): "gold_cf_share_", ("human", "analysts"): "gold_hf_share_",
}


def share_columns(shares: pd.DataFrame, kind: str, source: str) -> list[str]:
    """The share columns of one family: kind 'contributing' or 'human', source 'reader' (TF-IDF labels) or 'analysts' (human ASRS codes)."""
    if (kind, source) not in FACTOR_PREFIXES:
        raise ValueError(f"kind must be contributing or human and source reader or analysts, got {kind!r}, {source!r}")
    pre = FACTOR_PREFIXES[(kind, source)]
    cols = [c for c in shares.columns if c.startswith(pre)]
    if source == "reader":                       # 'cf_share_' is also the suffix part of 'gold_cf_share_': keep only the plain ones
        cols = [c for c in cols if not c.startswith("gold_")]
    return cols


def yearly_shares(shares: pd.DataFrame, kind: str, source: str, region: str | None = None, top: int = 6) -> pd.DataFrame:
    """Year x factor: the share of reports that carry each factor, weighted by the reports in each region-month.

    Returns the `top` factors with the highest overall share, long format: year, factor, share, reports."""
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
            rows.append({"year": year, "factor": c[len(pre):].replace("_", " "), "share": float((g[c].to_numpy() * w).sum() / w.sum()),
                         "reports": int(w.sum())})
    out = pd.DataFrame(rows)
    keep = out.groupby("factor")["share"].mean().sort_values(ascending=False).head(top).index
    return out[out["factor"].isin(keep)].reset_index(drop=True)
