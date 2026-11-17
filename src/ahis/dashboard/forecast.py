"""Data for the Forecast page and the Home headline: the pinned Phase 3 predictions and the saved result tables.

Rules kept here (docs/results/phase3_forecast.md, D-19, D-26):
  * the pinned predictions file is read as it is, never regenerated (gradient boosting differs across machines);
  * a forecast is always paired with its base rate; no function here sorts or ranks series;
  * Alaskan and Other have no forecast and are named as such, with the reason.
"""

from __future__ import annotations

import pandas as pd

from ..assistant.forecast_evidence import FIRST_MONTH, LAST_MONTH, NO_FORECAST_REGIONS, load_base_rates
from ..forecasting import expert as expert_rules
from . import mdtables as md

GROUPS = ("A", "A+", "A++", "B")
MODELS = {"logreg": "Logistic regression", "hgb": "Gradient boosting"}
PREDICTIONS = "data/processed/forecast/predictions.csv"
EXPERT_PREDICTIONS = "data/processed/forecast/expert_predictions.csv"
BASE_RATES = "configs/forecast_base_rates.yaml"
BACKTEST_MD = "docs/results/phase3_backtest.md"
PAIRED_MD = "docs/results/phase4_paired_tests.md"
SENSITIVITY_MD = "docs/results/phase5_sensitivity.md"
EXTENDED_MD = "docs/results/phase3_extended.md"
EXPERT_MD = "docs/results/phase4_expert_baseline.md"
AUTOENCODER_MD = "docs/results/phase4_autoencoder.md"
FORECAST_MD = "docs/results/phase3_forecast.md"
CATEGORY_LABELS = {"airspace_atc_conflict": "Airspace / ATC conflict", "altitude_track_deviation": "Altitude / track deviation",
                   "procedural_deviation": "Procedural deviation", "runway_ground_safety": "Runway / ground safety",
                   "equipment_problem": "Equipment problem"}
# The variants of phase3_extended.md, in the order of the file, with a plain description.
EXTENDED_VARIANTS = {"nowcast (lag 1, 2024+)": "Fresh ASRS features (month t-1 instead of t-7): an upper bound, not a forecast anyone could make today",
                     "long window (lag 7, 2022+)": "Longer test window (2022-01 to 2026-05, 53 months, 161 elevated) at the normal 6-month lag",
                     "nowcast + long (lag 1, 2022+)": "Both: fresh features and the longer window"}


def pretty_category(cat: str) -> str:
    return CATEGORY_LABELS.get(cat, cat.replace("_", " ").capitalize())


def load_predictions(path: str = PREDICTIONS) -> pd.DataFrame:
    df = pd.read_csv(md.resolve(path))
    need = {"region", "category", "month", "target", "prob", "model", "group"}
    if not need <= set(df.columns):
        raise ValueError(f"{path} lacks the columns {sorted(need - set(df.columns))}")
    return df


def load_expert(path: str = EXPERT_PREDICTIONS) -> pd.DataFrame | None:
    """The expert-rule probability per series-month, or None if the optional file has not been built."""
    p = md.resolve(path)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return df if {"region", "category", "month", "prob"} <= set(df.columns) else None


def series_list(pred: pd.DataFrame) -> list[tuple[str, str]]:
    """The series that have a forecast, alphabetical. A menu, not a ranking."""
    return sorted({(r, c) for r, c in zip(pred["region"], pred["category"])})


def base_rates(path: str = BASE_RATES) -> dict[tuple[str, str], float]:
    return load_base_rates(md.resolve(path))


def test_summary(pred: pd.DataFrame) -> dict:
    d = pred.drop_duplicates(["region", "category", "month"])
    return {"rows": int(len(d)), "positives": int(d["target"].sum()), "series": len(series_list(pred)), "months": int(d["month"].nunique()),
            "base_rate": float(d["target"].mean()), "first_month": str(d["month"].min()), "last_month": str(d["month"].max())}


def series_frame(pred: pd.DataFrame, region: str, category: str, model: str, expert: pd.DataFrame | None = None) -> pd.DataFrame:
    """One series for one model family: month, target (elevated or not), a probability column per group and, if given, the expert rules."""
    d = pred[(pred["region"] == region) & (pred["category"] == category) & (pred["model"] == model)]
    if d.empty:
        raise KeyError(f"no forecast rows for {region} / {category} / {model}")
    wide = d.pivot_table(index="month", columns="group", values="prob", aggfunc="first")
    target = d.groupby("month")["target"].first()
    out = wide.join(target).reset_index().sort_values("month").reset_index(drop=True)
    cols = ["month", "target"] + [g for g in GROUPS if g in out.columns]
    out = out[cols]
    if expert is not None:
        e = expert[(expert["region"] == region) & (expert["category"] == category)][["month", "prob"]].rename(columns={"prob": "rules"})
        out = out.merge(e.drop_duplicates("month"), on="month", how="left")
    return out


def series_card(frame: pd.DataFrame, base_rate: float) -> dict:
    """The honest summary of one series: months, elevated months, base rate. Never a score or a rank."""
    return {"months": int(len(frame)), "positives": int(frame["target"].sum()), "base_rate_before_test": float(base_rate),
            "base_rate_in_test": float(frame["target"].mean())}


def refusal_for_region(region: str) -> str | None:
    """The reason a region has no forecast (D-19), or None if the name is not a known dropped region."""
    return NO_FORECAST_REGIONS.get(" ".join(str(region).lower().replace("_", " ").split()))


def dropped_regions() -> dict[str, str]:
    """Display name -> reason, for the regions that show a refusal instead of a number."""
    return {k.title(): v for k, v in NO_FORECAST_REGIONS.items()}


def interval_contains_zero(lo: float, hi: float) -> bool:
    return lo <= 0 <= hi


# ---- saved tables --------------------------------------------------------------------------------------------------------------

def pooled_table(path: str = BACKTEST_MD) -> pd.DataFrame:
    """Pooled test results with every interval split into value, _lo and _hi columns."""
    t = md.find_table(path, "Pooled test results", must_have="pr_auc")
    t = md.expand_intervals(t, ["pr_auc", "roc_auc", "brier"])
    return md.numeric(t, ["n", "positives", "base_rate"])


def pooled_summary(pooled: pd.DataFrame) -> dict:
    """The ranges the page quotes in words, computed from the pooled table: PR-AUC and Brier over the four model groups of both families, the no-model
    Brier, and the Brier of a constant that already knew the test base rate."""
    mod = pooled[pooled["group"].isin(GROUPS)]
    br = float(pooled["base_rate"].iloc[0])
    nm = pooled[pooled["group"] == "base_rate_global"]
    return {"pr_lo": float(mod["pr_auc"].min()), "pr_hi": float(mod["pr_auc"].max()), "brier_lo": float(mod["brier"].min()), "brier_hi": float(mod["brier"].max()),
            "base_rate": br, "brier_no_model": float(nm["brier"].iloc[0]) if len(nm) else None, "brier_constant": br * (1 - br)}


def autoencoder_roc(path: str = AUTOENCODER_MD) -> float | None:
    """ROC-AUC of the autoencoder score alone on the elevated test months ('Sanity check: ... ROC-AUC 0.516')."""
    import re
    m = re.search(r"score alone ranks elevated test months with ROC-AUC (\d\.\d+)", md.read_text(path))
    return float(m.group(1)) if m else None


def excluding_zero(frame: pd.DataFrame) -> pd.DataFrame:
    """The rows whose interval does not contain 0."""
    return frame[(frame["lo"] > 0) | (frame["hi"] < 0)]


def paired_headline(path: str = PAIRED_MD) -> pd.DataFrame:
    """B vs A+ and B vs A++, the comparison the project exists to make."""
    return md.numeric(md.find_table(path, "Headline", must_have="diff"), ["diff", "lo", "hi", "p"])


def paired_context(path: str = PAIRED_MD) -> pd.DataFrame:
    return md.numeric(md.find_table(path, "Context", must_have="diff"), ["diff", "lo", "hi", "p"])


def paired_all(path: str = PAIRED_MD) -> pd.DataFrame:
    """Headline and context together: every one of the 16 paired comparisons."""
    return pd.concat([paired_headline(path), paired_context(path)], ignore_index=True)


def sensitivity_variants(path: str = SENSITIVITY_MD) -> pd.DataFrame:
    return md.numeric(md.find_table(path, "Variants", must_have="variant"), ["series", "regions", "test rows", "positives", "base rate"])


def sensitivity_b_vs_aplus(path: str = SENSITIVITY_MD) -> pd.DataFrame:
    return md.numeric(md.find_table(path, "B vs A+ in every variant", must_have="variant"), ["diff", "lo", "hi"])


def extended_b_vs_aplus(path: str = EXTENDED_MD) -> pd.DataFrame:
    """B vs A+ and B vs A++ on Brier for the nowcast and long-window variants (D-39), one row per variant, model and comparison."""
    rows = []
    for t in md.read_tables(path):
        if "comparison" not in t.frame.columns or t.heading not in EXTENDED_VARIANTS:
            continue
        f = md.numeric(t.frame, ["diff", "lo", "hi", "p"])
        f = f[(f["metric"] == "brier") & f["comparison"].isin(["B vs A+", "B vs A++"])]
        for _, r in f.iterrows():
            rows.append({"variant": t.heading, "what": EXTENDED_VARIANTS[t.heading], "model": r["model"], "comparison": r["comparison"],
                         "diff": r["diff"], "lo": r["lo"], "hi": r["hi"], "p": r["p"], "reading": r["reading"]})
    return pd.DataFrame(rows)


def extended_test_info(path: str = EXTENDED_MD) -> dict[str, str]:
    """The 'Test 2022-01..2026-05: 775 rows, 161 elevated, ...' line under each variant heading."""
    out, current = {}, None
    for ln in md.read_text(path).splitlines():
        if ln.startswith("## "):
            current = ln[3:].strip()
        elif current and ln.startswith("Test "):
            out[current] = ln.rstrip(".")
    return out


def autoencoder_ablation(path: str = AUTOENCODER_MD) -> pd.DataFrame:
    """Paired Brier differences of each group with the autoencoder score against the same group without it."""
    t = md.numeric(md.find_table(path, "Paired differences", must_have="diff"), ["diff", "lo", "hi", "p"])
    return t[t["metric"] == "brier"].reset_index(drop=True)


# ---- the expert-system baseline ---------------------------------------------------------------------------------------------------

def expert_rules_plain() -> dict[str, list[str]]:
    """The IF-THEN rules in words, per hazard category (read from the rule set itself, so the page cannot drift from it)."""
    return {cat: [name for name, _ in rules] for cat, rules in expert_rules.RULES.items()}


def expert_rule_count() -> int:
    return sum(len(v) for v in expert_rules.RULES.values())


def expert_levels(path: str = EXPERT_MD) -> pd.DataFrame:
    return md.numeric(md.find_table(path, "higher rule level", must_have="elevated_rate"), ["rows", "elevated", "elevated_rate"])


def expert_pooled(path: str = EXPERT_MD) -> pd.DataFrame:
    t = md.expand_intervals(md.find_table(path, "Pooled test results", must_have="pr_auc"), ["pr_auc", "roc_auc", "brier"])
    return md.numeric(t, ["n", "positives", "base_rate"])


def expert_vs_a(path: str = EXPERT_MD) -> pd.DataFrame:
    return md.numeric(md.find_table(path, "Rules vs the ML models", must_have="diff"), ["diff", "lo", "hi", "p"])


def hgb_rows_note(frame: pd.DataFrame) -> bool:
    """True if a table has gradient-boosting rows, so the page shows the machine-dependence caveat beside it."""
    return "model" in frame.columns and bool((frame["model"] == "hgb").any())


def period() -> tuple[str, str]:
    return FIRST_MONTH, LAST_MONTH
