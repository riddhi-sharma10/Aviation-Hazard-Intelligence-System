"""The monitor: monthly report counts per region and hazard category against each series' own recent past.

Everything here is descriptive or a restatement of the project's saved results:
  * the **baseline** of a month is the mean and standard deviation of the previous 12 months of the same series (the target rule
    of D-4, past data only); a month is **elevated** if its count is above mean + 1 SD;
  * months inside the filing lag (D-8) are marked **still filling**, because reports for them are still arriving;
  * **forecasts** are the rows of the pinned Phase 3 backtest (control models A+, never the text-signal model B), shown only
    next to the series' base rate and the caveat; there is no forecast outside the backtest months;
  * the **expert-rule** and **autoencoder** numbers are the two baselines of Phase 4, shown as such.
Regions and series are never ranked by danger: lists are in alphabetical order.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..assistant.forecast_evidence import CAVEAT, MODEL_LABELS, SHOWN_GROUP

CONTEXT_COLUMNS = {
    "wx_mean_max_temp_f": "Mean daily high (F)", "wx_total_precip_in": "Precipitation (in)", "wx_days_snow": "Days with snow",
    "wx_mean_wind_speed_kts": "Mean wind (kt)", "wx_days_high_wind_gust": "Days with high gusts",
    "bts_n_flights": "Flights", "bts_pct_arr_del15": "Arrivals delayed 15+ min (share)", "bts_pct_cancelled": "Cancelled (share)",
    "bts_mean_weather_delay_min": "Weather delay (min)"}
MIN_REPORTS_THIN = 150        # a non-viable series is listed (as thin) only if it has at least this many reports in all
TREND_UP, TREND_DOWN = 1.25, 0.80


def _num(x):
    """JSON-safe number: NaN and inf become None."""
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(f) or math.isinf(f)) else f


def build_series_table(cfg: dict) -> pd.DataFrame:
    """The long table the monitor reads: one row per series and month with count, baseline, elevated flag and the weather and traffic context."""
    from ..asrs import loader
    from ..config import resolve
    from ..forecasting import anomaly
    from ..planner import candidates as cd

    df = loader.read_clean(resolve(cfg["data"]["clean_path"]))
    reports = cd.report_table(df, cfg)
    wide = cd.counts_from_reports(reports, cfg)
    viable = set(cd.viable_series(wide, cfg))
    t = cfg["forecasting"]["target"]
    w, k = t["window_months"], t["k_sd"]
    roll = wide.rolling(w, min_periods=w)
    mean, sd = roll.mean().shift(1), roll.std(ddof=1).shift(1)
    defined = mean.notna() & (mean >= t["min_trailing_mean"])
    exclude = set(cfg["predictor"]["exclude_regions"])

    parts = []
    for (region, category) in wide.columns:
        if region in exclude:                       # Alaskan and Other are left out of the comparison (D-19)
            continue
        is_viable = (region, category) in viable
        if not is_viable and wide[(region, category)].sum() < MIN_REPORTS_THIN:
            continue
        c = wide[(region, category)]
        m, s = mean[(region, category)], sd[(region, category)]
        upper = m + k * s
        ok = defined[(region, category)]
        parts.append(pd.DataFrame({
            "region": region, "category": category, "month": c.index.astype(str), "count": c.to_numpy(),
            "baseline_mean": m.to_numpy(), "baseline_sd": s.to_numpy(), "upper": upper.to_numpy(),
            "elevated": np.where(ok, (c > upper).astype(float), np.nan), "viable": int(is_viable)}))
    table = pd.concat(parts, ignore_index=True)

    # weather, traffic and the autoencoder score, by region and month (the context of a series)
    weather = pd.read_csv(resolve(cfg["predictor"]["weather_path"]))
    bts = pd.read_csv(resolve(cfg["predictor"]["bts_path"]))
    X = anomaly.region_month_matrix(weather, bts)
    ae_cfg = cfg["predictor"]["autoencoder"]
    ae = anomaly.expanding_scores(X, min_history=ae_cfg["min_history_months"], hidden=tuple(ae_cfg["hidden"]), seed=cfg["predictor"]["seed"],
                                  max_iter=ae_cfg["max_iter"])
    ctx = X[["region", "month"] + [c for c in CONTEXT_COLUMNS if c in X.columns]].merge(ae, on=["region", "month"], how="left")
    return table.merge(ctx, on=["region", "month"], how="left")


class Monitor:
    def __init__(self, series: pd.DataFrame, predictions: pd.DataFrame | None = None, expert: pd.DataFrame | None = None,
                 filing_lag: int = 6):
        self.s = series.copy()
        self.s["month"] = self.s["month"].astype(str)
        self.last_month = str(self.s["month"].max())
        self.filing_lag = int(filing_lag)
        self.complete_through = str(pd.Period(self.last_month, "M") - self.filing_lag)
        self.pred = None
        if predictions is not None and len(predictions):
            p = predictions[predictions["group"] == SHOWN_GROUP]
            self.pred = {(r.region, r.category, r.month): r for r in
                         p.pivot_table(index=["region", "category", "month"], columns="model", values="prob", aggfunc="first").reset_index().itertuples()}
            self.actual = {(r.region, r.category, r.month): int(r.target) for r in
                           p.drop_duplicates(["region", "category", "month"]).itertuples()}
            self.test_base_rate = float(p.drop_duplicates(["region", "category", "month"])["target"].mean())
            self.test_months = (str(p["month"].min()), str(p["month"].max()))
        else:
            self.actual, self.test_base_rate, self.test_months = {}, None, None
        self.expert = {}
        if expert is not None and len(expert):
            self.expert = {(r.region, r.category, r.month): float(r.prob) for r in expert.itertuples()}
        self.test_start = self.test_months[0] if self.test_months else None

    @classmethod
    def load(cls, series_csv: str | Path, predictions_csv: str | Path | None = None, expert_csv: str | Path | None = None, filing_lag: int = 6):
        def read(p):
            return pd.read_csv(p) if p is not None and Path(p).exists() else None
        return cls(pd.read_csv(series_csv), read(predictions_csv), read(expert_csv), filing_lag)

    # ---- helpers --------------------------------------------------------------------------------------------------
    def series_keys(self, viable_only: bool = False) -> list[tuple[str, str, bool]]:
        d = self.s[["region", "category", "viable"]].drop_duplicates()
        if viable_only:
            d = d[d["viable"] == 1]
        return sorted((r, c, bool(v)) for r, c, v in d.itertuples(index=False))

    def _series(self, region: str, category: str) -> pd.DataFrame:
        d = self.s[(self.s["region"] == region) & (self.s["category"] == category)].sort_values("month")
        if d.empty:
            raise KeyError(f"no series {region} / {category}")
        return d.reset_index(drop=True)

    def base_rate(self, region: str, category: str) -> float | None:
        """Share of elevated months before the backtest period (the base rate the forecast is read against)."""
        d = self._series(region, category)
        d = d[d["elevated"].notna()]
        if self.test_start:
            d = d[d["month"] < self.test_start]
        return _num(d["elevated"].mean()) if len(d) else None

    def trend(self, d: pd.DataFrame) -> dict:
        """Descriptive only: the mean monthly count of the latest 12 complete months against the 12 before. Not a test, not a forecast."""
        done = d[d["month"] <= self.complete_through]
        recent, before = done["count"].tail(12), done["count"].iloc[-24:-12]
        if len(recent) < 12 or len(before) < 12 or before.mean() == 0:
            return {"direction": "unknown", "recent_mean": None, "earlier_mean": None, "ratio": None}
        ratio = float(recent.mean() / before.mean())
        direction = "up" if ratio >= TREND_UP else "down" if ratio <= TREND_DOWN else "flat"
        return {"direction": direction, "recent_mean": float(recent.mean()), "earlier_mean": float(before.mean()), "ratio": ratio}

    # ---- the two views ----------------------------------------------------------------------------------------------
    def overview(self, upto: str | None = None) -> dict:
        """One row per series for the watchlist: the latest complete month's count against its baseline, and a short history for a sparkline."""
        month = upto or self.complete_through
        rows = []
        for region, category, viable in self.series_keys():
            d = self._series(region, category)
            cur = d[d["month"] == month]
            cur = cur.iloc[0] if len(cur) else None
            hist = d[d["month"] <= month].tail(36)
            rows.append({"region": region, "category": category, "viable": viable,
                         "count": _num(cur["count"]) if cur is not None else None,
                         "baseline_mean": _num(cur["baseline_mean"]) if cur is not None else None,
                         "upper": _num(cur["upper"]) if cur is not None else None,
                         "elevated": (None if cur is None or pd.isna(cur["elevated"]) else bool(cur["elevated"])),
                         "trend": self.trend(d)["direction"],
                         "spark": [_num(x) for x in hist["count"]], "spark_upper": [_num(x) for x in hist["upper"]],
                         "months_elevated_last_12": int(d[(d["month"] <= month)].tail(12)["elevated"].fillna(0).sum())})
        flagged = [r for r in rows if r["elevated"]]
        return {"month": month, "complete_through": self.complete_through, "last_month": self.last_month, "filing_lag": self.filing_lag,
                "series": rows, "n_flagged": len(flagged), "n_defined": sum(r["elevated"] is not None for r in rows),
                "note": ("Counts are of filed reports, not incidents. Months after the complete-through month are still filling because reports "
                         "keep arriving for about six months (D-8). The order is alphabetical, not a ranking.")}

    def detail(self, region: str, category: str) -> dict:
        d = self._series(region, category)
        months = []
        for r in d.itertuples(index=False):
            key = (r.region, r.category, r.month)
            fc = None
            if self.pred and key in self.pred:
                row = self.pred[key]
                fc = {name: _num(getattr(row, m)) for m, name in MODEL_LABELS.items() if hasattr(row, m)}
            months.append({"month": r.month, "count": _num(r.count), "baseline_mean": _num(r.baseline_mean), "baseline_sd": _num(r.baseline_sd),
                           "upper": _num(r.upper), "elevated": None if pd.isna(r.elevated) else bool(r.elevated),
                           "partial": r.month > self.complete_through, "forecast": fc, "actual": self.actual.get(key),
                           "expert": _num(self.expert.get(key)), "ae_score": _num(r.ae_score),
                           "context": {c: _num(getattr(r, c, None)) for c in CONTEXT_COLUMNS}})
        in_test = [m for m in months if m["forecast"]]
        return {"region": region, "category": category, "viable": bool(d["viable"].iloc[0]), "months": months,
                "context_labels": CONTEXT_COLUMNS, "trend": self.trend(d), "base_rate": self.base_rate(region, category),
                "pooled_test_base_rate": _num(self.test_base_rate), "forecast_months": self.test_months,
                "forecast_n": len(in_test), "forecast_hits": sum(1 for m in in_test if m["actual"] == 1),
                "caveat": CAVEAT, "forecast_group": SHOWN_GROUP,
                "note": ("Forecasts are backtest rows from the pinned Phase 3 run (control models, no text signal), shown with the series' base rate. "
                         "They are only slightly better than chance, so read them as context, not as a prediction of any one month.")}
