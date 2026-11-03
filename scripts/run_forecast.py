"""Phase 3: rolling-origin backtest of the forecasting models on the real data.

    python scripts/run_forecast.py                       # A, A+, A++ with logreg and hgb, k_sd from config
    python scripts/run_forecast.py --include-b           # also Model B (the B vs A+ test is Phase 4)
    python scripts/run_forecast.py --k-sd 1.5 --tag ksd15 --model hgb

Steps: build the dataset and features (D-19 regions, D-8 lags), choose hyperparameters per model and group on the
val period only, then score the test period (months after splits.val_end) with an embargo (D-21). Writes
data/processed/forecast/predictions[_tag].csv (gitignored) and docs/results/phase3_backtest[_tag].md.
Every table shows the base rate next to the metrics.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.asrs import loader  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402
from ahis.forecasting import backtest as bt  # noqa: E402
from ahis.forecasting import dataset as ds  # noqa: E402
from ahis.forecasting import features as ft  # noqa: E402
from ahis.forecasting import run  # noqa: E402
from ahis.forecasting.models import MODEL_NAMES  # noqa: E402


def _md(df: pd.DataFrame, digits: int = 3) -> list[str]:
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return out


def main() -> None:
    cfg = load_config()
    pc = cfg["predictor"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k-sd", type=float, default=None, help="override the target's k_sd (sensitivity run)")
    ap.add_argument("--model", choices=list(MODEL_NAMES) + ["both"], default="both")
    ap.add_argument("--embargo", type=int, default=pc["embargo_months"])
    ap.add_argument("--include-b", action="store_true", help="also fit Model B (text-classifier shares)")
    ap.add_argument("--include-other", action="store_true",
                    help="D-19 sensitivity: keep the Other series and drop every weather column (Other has no station)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-dir", default=pc["out_dir"])
    a = ap.parse_args()

    df = loader.read_clean(resolve(cfg["data"]["clean_path"]))
    if df["narrative"].str.startswith("SYNTHETIC REPORT").any():
        sys.exit("Synthetic data: never report forecasting numbers from it.")
    wide = ds.build_counts(df, cfg)
    data, _ = ds.build_dataset(wide, cfg, k_sd=a.k_sd)
    weather, bts, shares = (pd.read_csv(resolve(pc[k])) for k in ("weather_path", "bts_path", "shares_path"))
    if a.include_other:
        frame, groups = ft.build_features(data, wide, weather, bts, shares, cfg, exclude_regions=["Alaskan"],
                                          drop_prefixes=("wx_",))
    else:
        frame, groups = ft.build_features(data, wide, weather, bts, shares, cfg)

    first_val = str(pd.Period(cfg["splits"]["train_end"], "M") + 1)
    last_val = cfg["splits"]["val_end"]
    first_test = str(pd.Period(last_val, "M") + 1)
    last_test = frame["month"].max()
    use = ["A", "A+", "A++"] + (["B"] if a.include_b else [])
    names = list(MODEL_NAMES) if a.model == "both" else [a.model]
    k_sd = a.k_sd if a.k_sd is not None else cfg["forecasting"]["target"]["k_sd"]
    print(f"k_sd {k_sd}; embargo {a.embargo}; val {first_val}..{last_val}; test {first_test}..{last_test}; "
          f"rows {len(frame)}; series {frame.groupby(['region', 'category']).ngroups}")

    preds, chosen = run.run_backtests(frame, groups, use, names, pc["models"], first_val, last_val, first_test,
                                      last_test, a.embargo, pc["seed"])
    for r in chosen.to_dict("records"):
        print(f"  {r['model']:6s} {r['group']:4s} chosen on val: {r['params']}")
    base = bt.baseline_predictions(frame, first_test, last_test, a.embargo)

    suffix = f"_{a.tag}" if a.tag else ""
    out = resolve(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / f"predictions{suffix}.csv", index=False)

    main = run.summary_table(preds, base, pc["n_boot"])

    by_cat = pd.concat({k: bt.score(d, by="category")["pr_auc"] for k, d in preds.groupby(["model", "group"], sort=False)},
                       axis=1)
    by_cat.columns = [f"{m}/{g}" for m, g in by_cat.columns]
    by_reg = pd.concat({k: bt.score(d, by="region")["pr_auc"] for k, d in preds.groupby(["model", "group"], sort=False)},
                       axis=1)
    by_reg.columns = [f"{m}/{g}" for m, g in by_reg.columns]
    support = preds.drop_duplicates(["region", "category", "month"])

    L = [f"# Phase 3 backtest (k_sd {k_sd}, embargo {a.embargo} months)", "",
         "Generated by `scripts/run_forecast.py`. Real data only. Rolling-origin, one model per test month, trained on",
         f"months up to t-1-{a.embargo}. Hyperparameters chosen on {first_val}..{last_val} by pooled Brier score; the test",
         f"period {first_test}..{last_test} chooses nothing. {len(support)} test rows over "
         f"{support.groupby(['region', 'category']).ngroups} series, base rate {support['target'].mean():.3f} "
         f"({int(support['target'].sum())} positives).", "",
         ("Sensitivity run (D-19): Other is INCLUDED and every weather column is dropped from every group. Other has no "
          "rows in region_month_shares.csv, so A++ and B carry no share information for its series (NaN plus the "
          "shares_missing flag)." if a.include_other else
          "Regions Alaskan and Other are left out (D-19). Each region's weather is one airport's weather standing in "
          "for the region. The B vs A+ test is Phase 4."), "",
         "## Pooled test results (base rate shown beside every metric)", "",
         f"Brackets: 95% interval from a bootstrap over whole test months ({pc['n_boot']} resamples, D-22).", ""]
    shown = main[["model", "group", "n", "positives", "base_rate"]].copy()
    for k in ("pr_auc", "roc_auc", "brier"):
        shown[k] = [f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in zip(main[k], main[f"{k}_lo"], main[f"{k}_hi"])]
    L += _md(shown) + ["", "PR-AUC of a score with no skill equals the base rate. Brier of the constant base rate is "
                          "base_rate * (1 - base_rate).", "",
          "## PR-AUC by category", ""] + _md(by_cat.reset_index()) + ["", "## PR-AUC by region", ""] + \
         _md(by_reg.reset_index()) + ["", "## Hyperparameters chosen on val", ""] + _md(chosen, 4)
    md = resolve("docs/results") / f"phase3_backtest{suffix}.md"
    md.write_text("\n".join(L) + "\n", encoding="utf-8")

    print(shown.to_string(index=False))
    print(f"Wrote {out / f'predictions{suffix}.csv'} and {md}")


if __name__ == "__main__":
    main()
