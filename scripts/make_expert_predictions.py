"""Write the expert-rule probability for every test series-month, so the dashboard can draw it beside the four models (spec page 5).

    python scripts/make_expert_predictions.py

Same rows, folds and embargo as scripts/run_expert.py (the rules are not tuned; only the risk-level probabilities are fitted on the training
fold). Writes data/processed/forecast/expert_predictions.csv (gitignored). The rules are deterministic, so this file is reproducible on any
machine, unlike the gradient-boosting rows. Real data only.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from ahis.asrs import loader  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402
from ahis.forecasting import backtest as bt  # noqa: E402
from ahis.forecasting import dataset as ds  # noqa: E402
from ahis.forecasting import expert as ex  # noqa: E402
from ahis.forecasting import features as ft  # noqa: E402

OUT = "data/processed/forecast/expert_predictions.csv"


def main() -> None:
    cfg = load_config()
    pc = cfg["predictor"]
    df = loader.read_clean(resolve(cfg["data"]["clean_path"]))
    if df["narrative"].str.startswith("SYNTHETIC REPORT").any():
        sys.exit("Synthetic data: never report forecasting numbers from it.")
    wide = ds.build_counts(df, cfg)
    data, _ = ds.build_dataset(wide, cfg)
    weather, bts, shares = (pd.read_csv(resolve(pc[k])) for k in ("weather_path", "bts_path", "shares_path"))
    frame, _ = ft.build_features(data, wide, weather, bts, shares, cfg)
    first_test = str(pd.Period(cfg["splits"]["val_end"], "M") + 1)
    p = bt.backtest(frame, ex.INPUT_COLUMNS, "expert", None, first_test, frame["month"].max(), pc["embargo_months"], pc["seed"])
    out = p[["region", "category", "month", "target", "prob"]].drop_duplicates(["region", "category", "month"])
    path = resolve(OUT)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"wrote {OUT}: {len(out)} series-months, {int(out['target'].sum())} elevated, base rate {out['target'].mean():.3f}")


if __name__ == "__main__":
    main()
