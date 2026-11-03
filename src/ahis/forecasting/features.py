"""Phase 3, step 2: features for one row per (region, category, month t). Every feature looks backwards only.

Lag rules (D-8): weather and traffic use data up to month t-1; anything built from ASRS (report counts, label
shares) uses data up to month t-1-filing_lag (6 months, so t-7), because reports keep arriving after the incident
month. Seasonality is month-of-year (sin/cos).

Feature groups are nested on the SAME rows: A+ = A + raw ASRS counts; A++ = A+ + human-coded shares;
B = A+ + text-classifier shares. A++ and B treat missing shares identically (NaN plus one missing flag), so the
B vs A++ comparison is fair. NaNs are left for the model pipeline to impute on the training fold only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["region", "category", "month"]


def _period(s: pd.Series) -> pd.Series:
    return pd.PeriodIndex(s.astype(str), freq="M").to_series(index=s.index)


def _lagged(rows: pd.DataFrame, source: pd.DataFrame, lag: int, cols: list[str], prefix: str) -> pd.DataFrame:
    """Value of `cols` from the source row `lag` months before each row's month, matched on region.

    The source is re-dated by +lag, so a source month s answers for row month s+lag. Rows with no source
    month (gap or start of the data) get NaN.
    """
    src = source[["region", "month"] + cols].copy()
    src["month"] = (_period(src["month"]) + lag).astype(str)
    src = src.rename(columns={c: f"{prefix}{c}" for c in cols})
    return rows[["region", "month"]].merge(src, on=["region", "month"], how="left").drop(columns=["region", "month"])


def _lagged_counts(wide: pd.DataFrame, lag: int, windows: list[int]) -> pd.DataFrame:
    """Own-series report counts at t-lag and trailing means ending at t-lag, plus the region total."""
    parts = {f"asrs_count_lag{lag}": wide.shift(lag)}
    for w in windows:
        parts[f"asrs_count_mean{w}_lag{lag}"] = wide.rolling(w, min_periods=w).mean().shift(lag)
    long = []
    for name, frame in parts.items():
        s = frame.stack(["airport", "category"], future_stack=True).rename(name)
        long.append(s)
    out = pd.concat(long, axis=1).reset_index()
    out = out.rename(columns={"airport": "region", "level_0": "month"})
    out["month"] = out["month"].astype(str)

    total = wide.T.groupby(level=0).sum().T                      # region total over the forecasting categories
    tot = pd.concat({f"asrs_region_total_lag{lag}": total.shift(lag),
                     f"asrs_region_total_mean{windows[0]}_lag{lag}":
                         total.rolling(windows[0], min_periods=windows[0]).mean().shift(lag)}, axis=1)
    tot = tot.stack(level=1, future_stack=True)
    tot.index.names = ["month", "region"]
    tot = tot.reset_index()
    tot["month"] = tot["month"].astype(str)
    return out.merge(tot, on=["month", "region"], how="left")


def build_features(dataset: pd.DataFrame, wide: pd.DataFrame, weather: pd.DataFrame, bts: pd.DataFrame,
                   shares: pd.DataFrame, cfg: dict, weather_traffic_lag: int | None = None,
                   asrs_lag: int | None = None, exclude_regions: list[str] | None = None,
                   drop_prefixes: tuple[str, ...] = ()) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Return (frame, groups). frame has region, category, month, target and every feature column;
    groups maps "A", "A+", "A++", "B" to their feature columns. The lag arguments exist so the leakage
    test can break them on purpose; normal callers leave them to the config. `exclude_regions` overrides
    the config list and `drop_prefixes` removes feature columns by name prefix from every group (D-19
    sensitivity run: keep Other, drop the weather columns "wx_")."""
    fc = cfg["forecasting"]
    pc = cfg["predictor"]
    wl = fc["weather_traffic_lag_months"] if weather_traffic_lag is None else weather_traffic_lag
    al = (1 + fc["asrs_filing_lag_months"]) if asrs_lag is None else asrs_lag

    excluded = pc["exclude_regions"] if exclude_regions is None else exclude_regions
    rows = dataset[~dataset["region"].isin(excluded)][KEYS + ["target"]].reset_index(drop=True)
    wide = wide.loc[:, [c for c in wide.columns if c[0] not in excluded]]

    # --- Group A: weather and traffic through t-1, seasonality
    wcols = [c for c in weather.columns if c not in ("station", "region", "month", "n_days_observed")]
    bcols = [c for c in bts.columns if c not in ("region", "month")]
    a = pd.concat([_lagged(rows, weather, wl, wcols, "wx_"), _lagged(rows, bts, wl, bcols, "bts_")], axis=1)
    moy = _period(rows["month"]).dt.month
    a["month_sin"] = np.sin(2 * np.pi * moy / 12)
    a["month_cos"] = np.cos(2 * np.pi * moy / 12)

    # --- Group A+ extra: raw ASRS counts through t-1-filing_lag
    counts = _lagged_counts(wide, al, list(pc["count_windows"]))
    aplus = rows[KEYS].merge(counts, on=KEYS, how="left").drop(columns=KEYS)

    # --- Shares through t-1-filing_lag: gold (A++) and classifier (B), same handling
    share_cols = [c for c in shares.columns if c.startswith(("cf_share_", "hf_share_"))]
    gold_cols = [c for c in shares.columns if c.startswith(("gold_cf_share_", "gold_hf_share_"))]
    gold = _lagged(rows, shares, al, gold_cols, "")
    text = _lagged(rows, shares, al, share_cols, "")
    seen = _lagged(rows, shares.assign(_present=1.0), al, ["_present"], "")["_present"]
    missing = pd.DataFrame({"shares_missing": seen.isna().astype(float).to_numpy()})

    frame = pd.concat([rows, a, aplus, gold, text, missing], axis=1)
    groups = {"A": list(a.columns)}
    groups["A+"] = groups["A"] + list(aplus.columns)
    groups["A++"] = groups["A+"] + gold_cols + ["shares_missing"]
    groups["B"] = groups["A+"] + share_cols + ["shares_missing"]
    if drop_prefixes:
        groups = {g: [c for c in cols if not c.startswith(drop_prefixes)] for g, cols in groups.items()}
        frame = frame.drop(columns=[c for c in frame.columns if c.startswith(drop_prefixes)])
    return frame, groups
