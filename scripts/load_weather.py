"""Load NOAA/ASOS daily weather (via the Iowa Environmental Mesonet archive) into airport-month,
then region-month, features.

Phase 0 prototype (D-9/D-2e, 2026-10-19): ASRS data couldn't be downloaded programmatically (the
real dbol.html tool blocks automated clicks - see docs/decisions.md). This source CAN be pulled
programmatically (IEM's daily.py CGI endpoint returns plain CSV, no form/popup), so Parth used the
browser-fetch pattern to pull ONE representative, highest-ASRS-volume airport per FAA region
(docs/decisions.md D-9) for the full 2018-01 to 2026-05 range:

    ORD (Great Lakes), EWR (Eastern), DEN (Northwest Mountain), CLT (Southern), IAH (Southwest),
    SFO (Western-Pacific), STL (Central), BOS (New England).

This is ONE station standing in for its whole region, not a true region-wide average - a
Phase-0-feasibility stand-in, not the real Phase 3 input. Before Phase 3, this should become an
average over several stations per region (the station list above is a reasonable starting set to
extend). Alaskan region has no representative here (ANC has only ~22 resolved reports in our whole
pull - negligible volume, not worth the extra station for Phase 0).

    python scripts/load_weather.py                              # reads data/raw/weather/*_daily.csv
    python scripts/load_weather.py --raw-dir data/raw/weather --out data/processed/weather_region_month.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.config import resolve  # noqa: E402
from ahis.data import airports  # noqa: E402


def load_one(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["day"] = pd.to_datetime(df["day"])
    df["month"] = df["day"].dt.to_period("M").astype(str)
    return df


def aggregate_month(df: pd.DataFrame) -> pd.DataFrame:
    """One station's daily rows -> one row per month of summary features."""
    g = df.groupby("month")
    out = pd.DataFrame({
        "mean_max_temp_f": g["max_temp_f"].mean(),
        "mean_min_temp_f": g["min_temp_f"].mean(),
        "days_precip": g["precip_in"].apply(lambda s: (s.fillna(0) > 0.01).sum()),
        "total_precip_in": g["precip_in"].sum(min_count=1),
        "days_snow": g["snow_in"].apply(lambda s: (s.fillna(0) > 0).sum()),
        "mean_wind_speed_kts": g["avg_wind_speed_kts"].mean(),
        "days_high_wind_gust": g["max_wind_gust_kts"].apply(lambda s: (s.fillna(0) >= 30).sum()),
        "mean_avg_rh": g["avg_rh"].mean(),
        "n_days_observed": g.size(),
    })
    return out.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default="data/raw/weather")
    ap.add_argument("--out", default="data/processed/weather_region_month.csv")
    a = ap.parse_args()

    raw_dir = resolve(a.raw_dir)
    files = sorted(raw_dir.glob("*_daily.csv"))
    if not files:
        sys.exit(f"No *_daily.csv files found in {raw_dir}")

    rows = []
    for f in files:
        station = f.stem.replace("_daily", "").upper()
        region = airports.faa_region(station)
        df = load_one(f)
        monthly = aggregate_month(df)
        monthly.insert(0, "station", station)
        monthly.insert(1, "region", region)
        rows.append(monthly)
        print(f"{station:5s} -> {region:20s} {len(monthly):3d} months "
              f"({monthly['month'].min()} to {monthly['month'].max()})")

    out = pd.concat(rows, ignore_index=True)
    out_path = resolve(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"\nWrote {out_path} ({len(out)} region-months, {out['region'].nunique()} regions)")
    print("NOTE: one representative station per region, not a multi-station regional average - see "
          "the module docstring and docs/decisions.md D-9.")


if __name__ == "__main__":
    main()
