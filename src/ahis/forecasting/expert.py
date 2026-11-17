"""Phase 4 (feature 13): an expert-system baseline for the elevated-month forecast.

A traditional rule-based AI baseline, to compare with the ML models of Phase 3. Hand-written IF-THEN rules over the
weather and traffic columns of Model A, one small rule set per hazard category. The rules were written from aviation-safety
domain knowledge BEFORE any result was run, and are NOT tuned on any validation or test data (`RULES_SHA256` in the
write-up records the hash of this rule block at that time). Nothing about them is learned except two things that are
fitted on the training fold only, exactly as in the ML models:
  * "high" means above the region's own 75th percentile of that column in the training fold;
  * the probability attached to each risk level is the training-fold elevated rate of (category, level), smoothed
    towards the category's base rate (so Brier and PR-AUC can be scored like any other model).

Risk level = number of rules that fire: 0 = LOW, 1 = MEDIUM, 2 or more = HIGH. Example of one rule, in words:
"IF it snowed on 3 or more days OR rained on 12 or more days THEN runway-ground risk +1" (contaminated surfaces).

Data limit: the weather columns are monthly aggregates from one station per region, so there is no visibility column and
the rules cannot say "IF visibility is low". They use what the data has: precipitation, snow, wind, delays, flights.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---- the rules (do not edit after results exist; a change must be a new, recorded decision) --------------------------------
# Each rule: (name, test). A test is a list of conditions combined with AND; "any_of" combines alternatives with OR.
# A condition is (column, kind, value): kind "abs_ge" = at least an absolute value; kind "hi" = above the region's training
# 75th percentile of the column.
RULES: dict[str, list[tuple[str, dict]]] = {
    "runway_ground_safety": [
        ("contaminated surfaces: snow on 3+ days OR rain on 12+ days",
         {"any_of": [("wx_days_snow", "abs_ge", 3), ("wx_days_precip", "abs_ge", 12)]}),
        ("gusty month: many high-gust days", {"all_of": [("wx_days_high_wind_gust", "hi", None)]}),
        ("congested airspace: heavy traffic AND high air-traffic-system delay",
         {"all_of": [("bts_n_flights", "hi", None), ("bts_mean_nas_delay_min", "hi", None)]}),
    ],
    "airspace_atc_conflict": [
        ("congestion: heavy traffic AND high air-traffic-system delay",
         {"all_of": [("bts_n_flights", "hi", None), ("bts_mean_nas_delay_min", "hi", None)]}),
        ("convective weather: high weather delay", {"all_of": [("bts_mean_weather_delay_min", "hi", None)]}),
        ("disrupted operations: many cancellations", {"all_of": [("bts_pct_cancelled", "hi", None)]}),
    ],
    "altitude_track_deviation": [
        ("strong or gusty wind", {"any_of": [("wx_days_high_wind_gust", "hi", None), ("wx_mean_wind_speed_kts", "hi", None)]}),
        ("convective weather: high weather delay", {"all_of": [("bts_mean_weather_delay_min", "hi", None)]}),
        ("heavy traffic", {"all_of": [("bts_n_flights", "hi", None)]}),
    ],
    "procedural_deviation": [
        ("heavy traffic", {"all_of": [("bts_n_flights", "hi", None)]}),
        ("time pressure: late-aircraft delays AND many delayed arrivals",
         {"all_of": [("bts_mean_late_aircraft_delay_min", "hi", None), ("bts_pct_arr_del15", "hi", None)]}),
        ("disrupted operations: many cancellations", {"all_of": [("bts_pct_cancelled", "hi", None)]}),
    ],
}
LEVELS = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}
FEATURE_COLUMNS = sorted({c for rs in RULES.values() for _, t in rs for conds in t.values() for c, _, _ in conds})
INPUT_COLUMNS = ["region", "category"] + FEATURE_COLUMNS


class ExpertRules:
    """Fit/predict_proba like the ML models, so the same backtest runs it. X needs `INPUT_COLUMNS`."""

    def __init__(self, smoothing: float = 10.0, quantile: float = 0.75):
        self.smoothing, self.quantile = smoothing, quantile

    def fit(self, X: pd.DataFrame, y) -> "ExpertRules":
        X, y = X.reset_index(drop=True), np.asarray(y, dtype=float)
        self.thresholds_ = {col: X.groupby("region")[col].quantile(self.quantile).to_dict() for col in FEATURE_COLUMNS}
        self.global_threshold_ = {col: float(X[col].quantile(self.quantile)) for col in FEATURE_COLUMNS}
        levels = self.risk_level(X)
        self.base_ = {c: float(y[(X["category"] == c).to_numpy()].mean()) if (X["category"] == c).any() else float(y.mean())
                      for c in set(RULES) | set(X["category"])}
        self.table_ = {}
        for c in self.base_:
            for lv in LEVELS:
                m = ((X["category"] == c).to_numpy()) & (levels == lv)
                self.table_[(c, lv)] = (float(y[m].sum() + self.smoothing * self.base_[c]) / (m.sum() + self.smoothing))
        return self

    def _fires(self, X: pd.DataFrame, cond) -> np.ndarray:
        col, kind, value = cond
        v = X[col].to_numpy(dtype=float)
        if kind == "abs_ge":
            return v >= value
        th = X["region"].map(self.thresholds_[col]).fillna(self.global_threshold_[col]).to_numpy(dtype=float)
        return v > th

    def rules_fired(self, X: pd.DataFrame) -> pd.DataFrame:
        """One 0/1 column per rule of the row's own category (other categories' columns are 0), for explanation."""
        X = X.reset_index(drop=True)
        out = {}
        for cat, rs in RULES.items():
            in_cat = (X["category"] == cat).to_numpy()
            for name, test in rs:
                if "any_of" in test:
                    fired = np.any([self._fires(X, c) for c in test["any_of"]], axis=0)
                else:
                    fired = np.all([self._fires(X, c) for c in test["all_of"]], axis=0)
                out[f"{cat}: {name}"] = (fired & in_cat).astype(int)
        return pd.DataFrame(out)

    def risk_level(self, X: pd.DataFrame) -> np.ndarray:
        fired = self.rules_fired(X)
        return np.minimum(fired.sum(axis=1).to_numpy(), 2)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X = X.reset_index(drop=True)
        lv = self.risk_level(X)
        p = np.array([self.table_.get((c, int(l)), self.base_.get(c, 0.2)) for c, l in zip(X["category"], lv)])
        return np.column_stack([1 - p, p])
