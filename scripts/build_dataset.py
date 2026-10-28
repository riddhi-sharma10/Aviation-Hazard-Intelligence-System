"""Phase 3 step 1: build the (region, category, month) dataset with the elevated target.

    python scripts/build_dataset.py                    # k_sd from config (D-4)
    python scripts/build_dataset.py --k-sd 1.5 --tag ksd15

Writes data/processed/forecast/dataset[_tag].csv (gitignored) and prints the base rates.
Cross-checks the viable series against data/processed/sparsity_series.csv when k_sd is the config value.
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
from ahis.forecasting import dataset as ds  # noqa: E402


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", default=cfg["data"]["clean_path"])
    ap.add_argument("--k-sd", type=float, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    df = loader.read_clean(resolve(a.clean))
    if df["narrative"].str.startswith("SYNTHETIC REPORT").any():
        sys.exit("Synthetic data: never build the forecasting dataset from it.")
    wide = ds.build_counts(df, cfg)
    dataset, viable = ds.build_dataset(wide, cfg, k_sd=a.k_sd)
    test_start = str(pd.Period(cfg["splits"]["val_end"], "M") + 1)
    rates = ds.base_rates(dataset, test_start)

    suffix = f"_{a.tag}" if a.tag else ""
    outdir = resolve("data/processed/forecast")
    outdir.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(outdir / f"dataset{suffix}.csv", index=False)

    print(f"k_sd = {a.k_sd if a.k_sd is not None else cfg['forecasting']['target']['k_sd']}; "
          f"viable series: {len(viable)}; rows: {len(dataset)}; test period from {test_start}")
    print(rates.round(3).to_string())

    ref = resolve("data/processed/sparsity_series.csv")
    if a.k_sd is None and ref.exists():
        s = pd.read_csv(ref)
        th = cfg["sparsity"]
        v = s[(s["mean_per_month"] >= th["min_mean_reports_per_month"])
              & (s["defined_months"] >= th["min_defined_months"])]
        same = set(zip(v["airport"], v["category"])) == set(zip(viable["airport"], viable["category"]))
        print(f"Viable series match sparsity_series.csv: {same} "
              f"(file: {len(v)} series, {int(v['test_positives'].sum())} test positives)")
    print(f"Wrote {outdir / f'dataset{suffix}.csv'}")


if __name__ == "__main__":
    main()
