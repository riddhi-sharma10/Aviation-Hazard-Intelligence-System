"""Phase 3 step 2: build the feature table for Models A, A+, A++ and B and check it for leakage.

    python scripts/build_features.py

Writes data/processed/forecast/features.csv (gitignored) and prints group sizes and missing-value counts.
Also repeats the leakage check on the REAL inputs: for a few months t, forbidden data (weather and traffic
dated t or later, ASRS counts and shares dated t-6 or later) is replaced by garbage and every feature row up
to t must stay the same.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.asrs import loader  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402
from ahis.forecasting import dataset as ds  # noqa: E402
from ahis.forecasting import features as ft  # noqa: E402


def _garbage(wide, weather, bts, shares, t, lag):
    p = pd.Period(t, "M")
    wide = wide.copy()
    wide.loc[wide.index >= p - (lag - 1)] = 999.0
    weather, bts, shares = weather.copy(), bts.copy(), shares.copy()
    for df in (weather, bts):
        num = df.select_dtypes("number").columns
        df.loc[df["month"] >= t, num] = -777.0
    sh = [c for c in shares.columns if "share" in c]
    shares.loc[shares["month"] >= str(p - (lag - 1)), sh] = -777.0
    return wide, weather, bts, shares


def main() -> None:
    cfg = load_config()
    pc = cfg["predictor"]
    df = loader.read_clean(resolve(cfg["data"]["clean_path"]))
    if df["narrative"].str.startswith("SYNTHETIC REPORT").any():
        sys.exit("Synthetic data: never build the forecasting features from it.")
    wide = ds.build_counts(df, cfg)
    data, _ = ds.build_dataset(wide, cfg)
    weather, bts, shares = (pd.read_csv(resolve(pc[k])) for k in ("weather_path", "bts_path", "shares_path"))

    frame, groups = ft.build_features(data, wide, weather, bts, shares, cfg)
    out = resolve(pc["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "features.csv", index=False)

    print(f"rows {len(frame)}, series {frame.groupby(['region', 'category']).ngroups}, "
          f"regions {sorted(frame['region'].unique())}")
    print("feature groups:", {k: len(v) for k, v in groups.items()})
    for k, cols in groups.items():
        print(f"  {k}: rows with any NaN feature = {int(frame[cols].isna().any(axis=1).sum())}")
    print(f"rows with undefined (missing) lagged shares: {int(frame['shares_missing'].sum())}")

    lag = 1 + cfg["forecasting"]["asrs_filing_lag_months"]
    cols = sorted({c for g in groups.values() for c in g})
    for t in ["2020-06", "2022-03", "2024-02", "2025-06"]:
        w2, wx2, b2, s2 = _garbage(wide, weather, bts, shares, t, lag)
        f2, _ = ft.build_features(data, w2, wx2, b2, s2, cfg)
        m = frame["month"] <= t
        same = np.allclose(frame.loc[m, cols].to_numpy(float), f2.loc[m, cols].to_numpy(float), equal_nan=True)
        print(f"leakage check t={t}: {'OK, features unchanged' if same else 'LEAK'}")
        if not same:
            sys.exit(1)
    print(f"Wrote {out / 'features.csv'}")


if __name__ == "__main__":
    main()
