"""Data for the Forecast page: the pinned Phase 3 predictions, the series' base rates, and the saved result tables.

Rules kept here (docs/results/phase3_forecast.md, D-19, D-26):
  * the pinned predictions file is read as it is, never regenerated (gradient boosting differs across machines);
  * a forecast is always paired with its base rate; there is no function that sorts or ranks series;
  * Alaskan and Other have no forecast and are named as such, with the reason.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from ..assistant.forecast_evidence import FIRST_MONTH, LAST_MONTH, NO_FORECAST_REGIONS, load_base_rates
from . import mdtables

GROUPS = ("A", "A+", "A++", "B")
MODELS = {"logreg": "Logistic regression", "hgb": "Gradient boosting"}
PREDICTIONS = "data/processed/forecast/predictions.csv"
BASE_RATES = "configs/forecast_base_rates.yaml"
BACKTEST_MD = "docs/results/phase3_backtest.md"
PAIRED_MD = "docs/results/phase4_paired_tests.md"
SENSITIVITY_MD = "docs/results/phase5_sensitivity.md"
CATEGORY_LABELS = {"airspace_atc_conflict": "Airspace / ATC conflict", "altitude_track_deviation": "Altitude / track deviation",
                   "procedural_deviation": "Procedural deviation", "runway_ground_safety": "Runway / ground safety",
                   "equipment_problem": "Equipment problem"}


def pretty_category(cat: str) -> str:
    return CATEGORY_LABELS.get(cat, cat.replace("_", " ").capitalize())


def load_predictions(path: str | Path = PREDICTIONS) -> pd.DataFrame:
    p = Path(path)
    if not p.is_absolute():
        p = mdtables.ROOT / p
    df = pd.read_csv(p)
    need = {"region", "category", "month", "target", "prob", "model", "group"}
    if not need <= set(df.columns):
        raise ValueError(f"{p.name} lacks the columns {sorted(need - set(df.columns))}")
    return df


def file_sha256(path: str | Path = PREDICTIONS) -> str:
    p = Path(path)
    if not p.is_absolute():
        p = mdtables.ROOT / p
    return hashlib.sha256(p.read_bytes()).hexdigest()


def series_list(pred: pd.DataFrame) -> list[tuple[str, str]]:
    """The series that have a forecast, in alphabetical order. Alphabetical on purpose: this is a menu, not a ranking."""
    return sorted({(r, c) for r, c in zip(pred["region"], pred["category"])})


def base_rates(path: str | Path = BASE_RATES) -> dict[tuple[str, str], float]:
    p = Path(path)
    if not p.is_absolute():
        p = mdtables.ROOT / p
    return load_base_rates(p)


def pooled_base_rate(pred: pd.DataFrame) -> float:
    """Share of elevated months over the test rows (each series-month counted once)."""
    d = pred.drop_duplicates(["region", "category", "month"])
    return float(d["target"].mean())


def test_summary(pred: pd.DataFrame) -> dict:
    d = pred.drop_duplicates(["region", "category", "month"])
    return {"rows": int(len(d)), "positives": int(d["target"].sum()), "series": len(series_list(pred)),
            "months": int(d["month"].nunique()), "base_rate": float(d["target"].mean()),
            "first_month": str(d["month"].min()), "last_month": str(d["month"].max())}


def series_frame(pred: pd.DataFrame, region: str, category: str, model: str) -> pd.DataFrame:
    """One series for one model family: month, target (elevated or not) and one probability column per group."""
    d = pred[(pred["region"] == region) & (pred["category"] == category) & (pred["model"] == model)]
    if d.empty:
        raise KeyError(f"no forecast rows for {region} / {category} / {model}")
    wide = d.pivot_table(index="month", columns="group", values="prob", aggfunc="first")
    target = d.groupby("month")["target"].first()
    out = wide.join(target).reset_index().sort_values("month").reset_index(drop=True)
    return out[["month", "target"] + [g for g in GROUPS if g in out.columns]]


def series_card(frame: pd.DataFrame, base_rate: float) -> dict:
    """The honest summary of one series: how many test months, how many elevated, its base rate. Never a score or a rank."""
    return {"months": int(len(frame)), "positives": int(frame["target"].sum()), "base_rate_before_test": float(base_rate),
            "base_rate_in_test": float(frame["target"].mean())}


def refusal_for_region(region: str) -> str | None:
    """The reason a region has no forecast (D-19), or None if the name is not a known dropped region."""
    return NO_FORECAST_REGIONS.get(" ".join(str(region).lower().replace("_", " ").split()))


# ---- the saved tables ---------------------------------------------------------------------------------------------------------

def pooled_table(path: str | Path = BACKTEST_MD) -> pd.DataFrame:
    """The pooled test results of docs/results/phase3_backtest.md with the intervals split into value, _lo and _hi columns."""
    t = mdtables.find_table(path, "Pooled test results", must_have="pr_auc")
    t = mdtables.expand_intervals(t, ["pr_auc", "roc_auc", "brier"])
    return mdtables.numeric(t, ["n", "positives", "base_rate"])


def paired_headline(path: str | Path = PAIRED_MD) -> pd.DataFrame:
    """B vs A+ and B vs A++ (the comparison the project exists to make), numeric."""
    t = mdtables.find_table(path, "Headline", must_have="diff")
    return mdtables.numeric(t, ["diff", "lo", "hi", "p"])


def paired_context(path: str | Path = PAIRED_MD) -> pd.DataFrame:
    t = mdtables.find_table(path, "Context", must_have="diff")
    return mdtables.numeric(t, ["diff", "lo", "hi", "p"])


def sensitivity_variants(path: str | Path = SENSITIVITY_MD) -> pd.DataFrame:
    return mdtables.find_table(path, "Variants", must_have="variant")


def sensitivity_b_vs_aplus(path: str | Path = SENSITIVITY_MD) -> pd.DataFrame:
    t = mdtables.find_table(path, "B vs A+ in every variant", must_have="variant")
    return mdtables.numeric(t, ["diff", "lo", "hi"])


def interval_excludes_zero(lo: float, hi: float) -> bool:
    return not (lo <= 0 <= hi)


def test_period() -> tuple[str, str]:
    return FIRST_MONTH, LAST_MONTH
