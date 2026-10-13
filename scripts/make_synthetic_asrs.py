"""Generate SYNTHETIC ASRS-like data so the pipeline can be tested before real data arrives.

*** THIS IS NOT REAL DATA. ***  Every ACN starts with 9 and every narrative starts with
"SYNTHETIC REPORT". Never quote results from this data. Its only job is to check that the loader,
the sparsity check and the eval code run end to end. The sparsity verdict on synthetic data means
nothing.

Usage:
    python scripts/make_synthetic_asrs.py
    python scripts/load_asrs.py --raw-dir data/raw/synthetic --out data/interim/synthetic_clean.csv
    python scripts/sparsity_report.py --clean data/interim/synthetic_clean.csv --tag synthetic
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.asrs import taxonomy  # noqa: E402

AIRPORTS = ("ORD ATL DFW DEN LAX SFO SEA LAS PHX MCO MIA BOS JFK LGA EWR IAH MSP DTW PHL CLT "
            "SLC BWI DCA IAD SAN TPA PDX STL MCI AUS DAL HOU OAK SJC SMF RDU CLE PIT CVG IND").split()

# (raw anomaly text, relative weight) - written in the style we EXPECT, not copied from a real file.
ANOMALIES = [
    ("Ground Incursion Runway", 4), ("Ground Excursion Taxiway", 2), ("Ground Conflict, Less Severe", 2),
    ("Deviation - Altitude Excursion From Assigned Altitude", 8), ("Deviation - Track / Heading All Types", 5),
    ("Deviation - Speed All Types", 3), ("Airspace Violation All Types", 3), ("ATC Issues All Types", 6),
    ("Conflict Airborne Conflict", 3), ("Deviation / Discrepancy - Procedural Clearance", 9),
    ("Aircraft Equipment Less Severe", 7), ("Inflight Event / Encounter Weather / Turbulence", 4),
    ("Inflight Event / Encounter Unstabilized Approach", 3), ("Inflight Event / Encounter Bird / Animal", 2),
    ("No Specific Anomaly Occurred All Types", 2), ("Flight Deck/Cabin/Aircraft Event Illness / Injury", 1),
]
PHASES = ["Takeoff / Launch", "Climb", "Cruise", "Descent", "Initial Approach", "Final Approach", "Landing", "Taxi"]

SECTIONS = ["ACN", "Time", "Place", "Place", "Aircraft 1", "Events", "Assessments", "Assessments",
            "Person 1", "Report 1", "Report 1.2"]
FIELDS = ["ACN", "Date", "Locale Reference", "State Reference", "Flight Phase", "Anomaly",
          "Contributing Factors / Situations", "Primary Problem", "Human Factors", "Narrative", "Synopsis"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data/raw/synthetic/SYNTHETIC_asrs_export.csv"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--start", default="2018-01")
    ap.add_argument("--end", default="2025-12")
    ap.add_argument("--zzz-share", type=float, default=0.2, help="share of reports at an unresolved airport")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    tax = taxonomy.load_taxonomy()
    cf = taxonomy.axis_labels("contributing_factor", tax)
    pp = taxonomy.axis_labels("primary_problem", tax)
    hf = taxonomy.axis_labels("human_factor", tax)
    rates = np.exp(rng.normal(0.8, 0.9, size=len(AIRPORTS)))          # total reports/month per airport
    weights = np.array([w for _, w in ANOMALIES], dtype=float)
    weights /= weights.sum()

    rows, n = [], 0
    for month in pd.period_range(a.start, a.end, freq="M"):
        season = 1 + 0.25 * np.sin(2 * np.pi * (month.month - 1) / 12)
        for code, rate in zip(AIRPORTS, rates):
            for _ in range(rng.poisson(rate * season)):
                n += 1
                k = 1 + int(rng.random() < 0.3)
                anoms = [ANOMALIES[i][0] for i in rng.choice(len(ANOMALIES), size=k, replace=False, p=weights)]
                locale = "ZZZ.Airport" if rng.random() < a.zzz_share else f"{code}.Airport"
                cfs = list(rng.choice(cf, size=1 + int(rng.integers(0, 3)), replace=False))
                hfs = list(rng.choice(hf, size=int(rng.integers(0, 3)), replace=False))
                narrative = (f"SYNTHETIC REPORT (not real). Simulated event: {'; '.join(anoms)}. "
                             f"Simulated contributing factors: {', '.join(cfs)}.")
                rows.append([f"9{n:06d}", f"{month.year:04d}{month.month:02d}", locale, "ST",
                             rng.choice(PHASES), "; ".join(anoms), "; ".join(cfs), rng.choice(pp),
                             "; ".join(hfs), narrative, "SYNTHETIC synopsis."])

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(SECTIONS)
        w.writerow(FIELDS)
        w.writerows(rows)
    print(f"Wrote {len(rows):,} SYNTHETIC reports to {out}")
    print("Reminder: synthetic data is for testing the code only. Do not report numbers from it.")


if __name__ == "__main__":
    main()
