"""Candidate items for the planner (D-35): one per (FAA region, hazard category, complete month) over the viable forecast series.

Everything here uses PAST data only. A candidate month must be complete (at most t-1-filing lag, D-8, so at most t-7 for the planning month t), its
baseline is the series' own trailing months before it (the target rule of D-4 applied to a past month, so it is not a forecast), and the theme
share compares the month with the same series' earlier months. Counts and region mapping are the ones the forecast uses (`forecasting.sparsity`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

from ..data import airports
from ..forecasting import dataset as ds

THEME_AXES = ("contributing_factor", "human_factor")        # the anomaly axis is left out: it defines the hazard category, so it would be circular


@dataclass
class Item:
    item_id: str                       # "Eastern|procedural_deviation|2025-08"
    region: str
    category: str
    month: str
    n_reports: int
    baseline_mean: float | None        # None when the series has too little history before this month
    baseline_sd: float | None
    excess_sd: float                   # (count - mean) / sd, capped later; 0 when the baseline is undefined
    elevated: bool                     # the target rule of D-4, on this past month
    baseline_ok: bool                  # baseline defined and its mean at least min_trailing_mean (otherwise the target is undefined, D-4)
    acns: list[str] = field(default_factory=list)
    theme_label: str | None = None     # "axis:label" whose share rose most against the series' earlier months
    theme_share: float = 0.0           # that rise, between 0 and 1
    graph_strength: float = 0.0
    graph_path: list[str] | None = None
    score: float = 0.0
    components: dict = field(default_factory=dict)

    @property
    def series(self) -> tuple[str, str]:
        return (self.region, self.category)


def report_table(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per (report, hazard category) with a resolved airport in the date range: acn (string), region, category, month."""
    cats = list(cfg["forecasting"]["categories"])
    start, end = cfg["data"]["date_range"]["start"], cfg["data"]["date_range"]["end"]
    d = df[df["airport_resolved"] & (df["month"] >= start) & (df["month"] <= end)].copy()
    d["region"] = d["airport"].map(airports.faa_region)
    d = d[["acn", "region", "month", "hazard_categories"]].explode("hazard_categories").rename(columns={"hazard_categories": "category"})
    d = d[d["category"].isin(cats)]
    d["acn"] = d["acn"].astype(str)
    return d.reset_index(drop=True)


def counts_from_reports(reports: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Wide monthly counts (rows = months, columns = (region, category)); same table as `forecasting.dataset.build_counts`, built from the report table."""
    start, end = cfg["data"]["date_range"]["start"], cfg["data"]["date_range"]["end"]
    months = pd.period_range(start, end, freq="M")
    g = reports.groupby(["month", "region", "category"]).size().unstack(["region", "category"]).fillna(0.0)
    g.index = pd.PeriodIndex(g.index, freq="M")
    return g.reindex(months, fill_value=0.0)


def viable_series(wide: pd.DataFrame, cfg: dict) -> list[tuple[str, str]]:
    """The viable (region, category) series of the main comparison: the sparsity thresholds, and the regions left out in D-19."""
    _, viable = ds.build_dataset(wide, cfg)
    out = {(r, c) for r, c in zip(viable["airport"], viable["category"])}
    return sorted(s for s in out if s[0] not in cfg["predictor"]["exclude_regions"])


def window_months(planning_month: str, window: int, filing_lag: int) -> list[str]:
    """The latest `window` complete months at the planning month t: the last is t-1-filing_lag (a month's reports are only complete that long after)."""
    last = pd.Period(planning_month, "M") - (1 + filing_lag)
    return [str(last - i) for i in range(window - 1, -1, -1)]


def label_sets(long: pd.DataFrame) -> dict[str, frozenset]:
    """acn -> labels the classifier predicted ("axis:label") on the theme axes, from labels_long.csv (acn, axis, label, predicted)."""
    d = long[(long["predicted"] == 1) & (long["axis"].isin(THEME_AXES))]
    out: dict[str, set] = {}
    for acn, axis, lab in zip(d["acn"].astype(str), d["axis"], d["label"]):
        out.setdefault(acn, set()).add(f"{axis}:{lab}")
    return {k: frozenset(v) for k, v in out.items()}


def _theme(item_acns: list[str], base_acns: list[str], labels: dict[str, frozenset]) -> tuple[str | None, float]:
    """The label whose share among this month's reports rose most against the same series' earlier months (0 to 1), and by how much."""
    if not item_acns or not base_acns:
        return None, 0.0
    cur = Counter(l for a in item_acns for l in labels.get(a, ()))
    base = Counter(l for a in base_acns for l in labels.get(a, ()))
    best, best_rise = None, 0.0
    for lab, n in cur.items():
        rise = n / len(item_acns) - base.get(lab, 0) / len(base_acns)
        if rise > best_rise or (rise == best_rise and best is not None and lab < best):
            best, best_rise = lab, rise
    return best, max(0.0, best_rise)


def build_candidates(planning_month: str, wide: pd.DataFrame, reports: pd.DataFrame, series: Iterable[tuple[str, str]], cfg: dict,
                     labels: dict[str, frozenset] | None = None, _index: dict | None = None) -> list[Item]:
    """All candidate items of one planning month, scores not yet set (see scoring.score_items). `_index` lets a caller reuse the acn lookup."""
    pc, fc = cfg["planner"], cfg["forecasting"]
    tcfg = fc["target"]
    months = window_months(planning_month, pc["window_months"], fc["asrs_filing_lag_months"])
    B = pc["baseline_months"]
    roll = wide.rolling(B, min_periods=B)
    mean, sd = roll.mean().shift(1), roll.std(ddof=1).shift(1)
    idx = _index if _index is not None else reports.groupby(["region", "category", "month"])["acn"].apply(list).to_dict()
    cap = pc["cap_excess_sd"]
    out = []
    for region, cat in series:
        if (region, cat) not in wide.columns:
            continue
        for m in months:
            p = pd.Period(m, "M")
            if p not in wide.index:
                continue
            n = float(wide.loc[p, (region, cat)])
            mu, s = mean.loc[p, (region, cat)], sd.loc[p, (region, cat)]
            ok = bool(pd.notna(mu) and pd.notna(s) and mu >= tcfg["min_trailing_mean"])
            if ok:
                excess = float((n - mu) / s) if s > 0 else (cap if n > mu else 0.0)
                elevated = bool(n > mu + tcfg["k_sd"] * s)
            else:
                excess, elevated = 0.0, False
            acns = idx.get((region, cat, m), [])
            base = [a for k in range(1, B + 1) for a in idx.get((region, cat, str(p - k)), [])]
            theme, share = _theme(acns, base, labels) if (labels is not None and ok) else (None, 0.0)
            out.append(Item(item_id=f"{region}|{cat}|{m}", region=region, category=cat, month=m, n_reports=int(n),
                            baseline_mean=None if pd.isna(mu) else float(mu), baseline_sd=None if pd.isna(s) else float(s),
                            excess_sd=excess, elevated=elevated, baseline_ok=ok, acns=list(acns), theme_label=theme, theme_share=share))
    return out
