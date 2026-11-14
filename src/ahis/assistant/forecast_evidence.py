"""Forecast evidence for the assistant (Phase 5, D-31): one row of the Phase 3 backtest, shown with its base rate.

    lookup(region, category, month)        -> Evidence(kind="forecast") or None
    explain_none(region, category, month)  -> a sentence saying why there is no forecast row
    why_none(region, category, month)      -> (refusal reason code, sentence)

What is shown and why (D-31):
  * Only the A+ control, both model families. Showing Model B alone would favour the text signal, which Phase 3 found
    does not help (D-25).
  * Every row carries the base rate (the series' share of elevated months before the test period, which was known at
    forecast time, and the pooled share in the test period) and a standing caveat. compose.py refuses to show a forecast
    that has no base rate or no caveat.
  * Only the 16 series and the test months 2024-01..2026-05 exist. Anything else returns None with a reason; no number
    is ever made up.
  * Nothing here ranks or sorts series, on purpose (docs/results/phase3_forecast.md: 5 to 9 positives per series is far
    too few to call any series strongest or weakest).

The predictions file is the one pinned in D-31 (sha256 in configs/project.yaml). Do not regenerate it: the
gradient-boosting rows differ across machines (D-26).
"""

from __future__ import annotations

import hashlib
import re
import warnings
from pathlib import Path

import pandas as pd
import yaml

from ..config import load_config, resolve
from .types import Evidence

FIRST_MONTH, LAST_MONTH = "2024-01", "2026-05"       # the test period of the backtest (splits.val_end + 1 .. last data month)
SHOWN_GROUP = "A+"
# probabilities keys are printed as they are by compose.py, so they are readable names; raw keys are kept for the checker
MODEL_LABELS = {"logreg": "logistic regression", "hgb": "gradient boosting"}

# Regions that exist in our data but have no forecast, and why (D-19, KNOWN_LIMITATIONS 3).
NO_FORECAST_REGIONS = {
    "alaskan": "Alaskan has only about 37 reports in all and no series with enough reports to forecast.",
    "new england": "New England has no series with enough reports to forecast.",
    "central": "Central has no series with enough reports to forecast.",
    "other": "Other is a catch-all bucket of airports outside our region table, with no weather station, so it was left out of the forecast (D-19).",
}
FORECAST_CATEGORIES = ("airspace_atc_conflict", "altitude_track_deviation", "procedural_deviation", "runway_ground_safety",
                       "equipment_problem")

CAVEAT = ("These forecasts are weak: the control models score only slightly above chance (PR-AUC about 0.26 and 0.29 against 0.24 for a model with no skill), "
          "so treat a probability as a rough guide, not a prediction. 'Elevated' means the report count is above the mean plus one standard "
          "deviation of the previous 12 months. Gradient-boosting numbers can differ between machines (D-26), and the most recent months may "
          "be incomplete because reports are filed late.")


def _norm(text: str) -> str:
    return re.sub(r"[\s_\-/]+", " ", str(text).strip().lower())


def _category_key(text: str) -> str:
    return _norm(text).replace(" ", "_")


def _month_key(month) -> str | None:
    """'2025-03' (also '2025-3' or a pandas Period) -> '2025-03'; anything else -> None."""
    m = re.fullmatch(r"(\d{4})-(\d{1,2})", str(month).strip())
    if not m or not 1 <= int(m.group(2)) <= 12:
        return None
    return f"{m.group(1)}-{int(m.group(2)):02d}"


def _blank(x) -> bool:
    return x is None or not str(x).strip()


def series_base_rates_from_dataset(dataset: pd.DataFrame, cutoff: str = FIRST_MONTH) -> pd.DataFrame:
    """Share of elevated months per series over the months BEFORE the test period (known when the forecast was made)."""
    d = dataset[dataset["month"] < cutoff]
    g = d.groupby(["region", "category"])["target"].agg(base_rate="mean", months="size").reset_index()
    return g


def load_base_rates(path: str | Path) -> dict[tuple[str, str], float]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {(r["region"], r["category"]): float(r["base_rate"]) for r in data["series"]}


class ForecastTable:
    """The backtest rows of the pinned predictions file for the shown group, indexed for lookup."""

    def __init__(self, predictions: pd.DataFrame, series_base: dict[tuple[str, str], float], source: dict | None = None):
        p = predictions[predictions["group"] == SHOWN_GROUP]
        if p.empty:
            raise ValueError(f"no rows for group {SHOWN_GROUP!r} in the predictions")
        wide = p.pivot_table(index=["region", "category", "month"], columns="model", values="prob", aggfunc="first")
        target = p.groupby(["region", "category", "month"])["target"].first()
        missing = [m for m in MODEL_LABELS if m not in wide.columns]
        if missing:
            raise ValueError(f"predictions lack the models {missing}")
        self._rows = {key: {"probs": {m: float(wide.loc[key, m]) for m in MODEL_LABELS}, "target": int(target.loc[key])}
                      for key in wide.index}
        self.series = sorted({(r, c) for r, c, _ in self._rows})
        self._region_by_norm = {_norm(r): r for r, _ in self.series}
        self._series_base = dict(series_base)
        absent = [s for s in self.series if s not in self._series_base]
        if absent:
            raise ValueError(f"no base rate for series {absent}")
        test = p.drop_duplicates(["region", "category", "month"])
        self.pooled_test_base_rate = float(test["target"].mean())
        self.source = dict(source or {})

    # ---- input handling -----------------------------------------------------------------------------------------
    def _resolve(self, region, category, month) -> tuple[str | None, str, str | None]:
        reg = self._region_by_norm.get(_norm(region)) if region is not None else None
        return reg, _category_key(category) if category is not None else "", _month_key(month) if month is not None else None

    # ---- the two public answers ---------------------------------------------------------------------------------
    def why_none(self, region, category, month) -> tuple[str, str]:
        """(refusal reason code, sentence) for a (region, category, month) that has no forecast row.

        Returns ("", "") if there IS a row, so the caller can tell the two cases apart."""
        if _blank(region) or _blank(category) or _blank(month):
            return "unclear_forecast", "I need a region, a hazard category and a month to look up a forecast."
        reg, cat, mon = self._resolve(region, category, month)
        key_region = _norm(region)
        if mon is None:
            return "unclear_forecast", "I need the month as year and month, for example 2025-03."
        if reg is None:
            if key_region in NO_FORECAST_REGIONS:
                return "dropped_region", NO_FORECAST_REGIONS[key_region]
            return "dropped_region", f"{region!r} is not one of the regions in this forecast."
        if mon < FIRST_MONTH:
            return "month_out_of_range", (f"The models were fitted and tuned on months before {FIRST_MONTH}, so there is no out-of-sample "
                                          f"forecast for {mon}. Forecasts exist for {FIRST_MONTH} to {LAST_MONTH}.")
        if mon > LAST_MONTH:
            return "future_month", f"There is no data after {LAST_MONTH}, so there is no forecast row for {mon}. Forecasts exist for {FIRST_MONTH} to {LAST_MONTH}."
        if (reg, cat) not in self._series_base:
            if cat not in FORECAST_CATEGORIES:
                return "series_not_viable", (f"{category!r} is not one of the five hazard categories that were forecast "
                                             f"({', '.join(FORECAST_CATEGORIES)}).")
            return "series_not_viable", (f"{reg}, {cat.replace('_', ' ')} does not have enough reports to forecast: a series needed at least 2 reports a month "
                                         "on average and 24 months of defined history, and 16 series passed.")
        if (reg, cat, mon) not in self._rows:
            return "series_month_not_covered", ("The elevated flag is undefined for that month: the series had fewer than 12 months of history, "
                                                "or its trailing mean was below 1, so there is no forecast row.")
        return "", ""

    def explain_none(self, region, category, month) -> str:
        return self.why_none(region, category, month)[1]

    def lookup(self, region, category, month) -> Evidence | None:
        reg, cat, mon = self._resolve(region, category, month)
        if reg is None or mon is None or (reg, cat, mon) not in self._rows:
            return None
        row = self._rows[(reg, cat, mon)]
        payload = {
            "region": reg, "category": cat, "month": mon, "group": SHOWN_GROUP,
            "probabilities": {MODEL_LABELS[m]: p for m, p in row["probs"].items()},
            "probabilities_raw": dict(row["probs"]),
            "actual": bool(row["target"]),
            "base_rate_series": self._series_base[(reg, cat)],
            "base_rate_pooled": self.pooled_test_base_rate,
            "caveat": CAVEAT,
            "source": self.source,
        }
        claim = f"Forecast row for {reg}, {cat.replace('_', ' ')}, {mon} (control models, no text signal)"
        return Evidence(kind="forecast", claim=claim, acns=[], payload=payload, score=1.0)

    def covered_months(self, region, category) -> list[str]:
        """Months with a forecast row for one series (used by tests and the question checks)."""
        reg, cat, _ = self._resolve(region, category, FIRST_MONTH)
        return sorted(m for r, c, m in self._rows if (r, c) == (reg, cat))


# ---- the default table, loaded once from the files named in configs/project.yaml ---------------------------------------
_cache: dict[str, ForecastTable] = {}


def _settings() -> dict:
    return load_config()["assistant"]["evaluation"]


def default_table() -> ForecastTable:
    if "table" not in _cache:
        s = _settings()
        path = resolve(s["predictions_path"])
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: unzip predictions_phase3_pinned.zip from the shared Drive there (D-31). "
                                    "Do not regenerate it: the gradient-boosting rows differ across machines (D-26).")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if s.get("predictions_sha256") and sha != s["predictions_sha256"]:
            warnings.warn(f"{path.name} does not match the pinned file (sha256 {sha[:12]}..., expected {s['predictions_sha256'][:12]}...): "
                          "the numbers may differ from docs/results/phase3_forecast.md", stacklevel=2)
        source = {"file": path.name, "sha256": sha, "matches_pinned": sha == s.get("predictions_sha256")}
        _cache["table"] = ForecastTable(pd.read_csv(path), load_base_rates(resolve(s["base_rates_path"])), source)
    return _cache["table"]


def lookup(region, category, month) -> Evidence | None:
    return default_table().lookup(region, category, month)


def explain_none(region, category, month) -> str:
    return default_table().explain_none(region, category, month)


def why_none(region, category, month) -> tuple[str, str]:
    return default_table().why_none(region, category, month)
