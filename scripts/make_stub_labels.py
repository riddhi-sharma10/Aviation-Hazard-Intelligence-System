"""Write a SYNTHETIC stand-in for labels_long.csv (+ hazard rows) so the graph code can run before P1's real file.

Planted structure: Fatigue -> Workload / Deviation - Altitude, Staffing -> ATC Issue, etc.
ACNs start with 9 (synthetic, per CLAUDE.md). NEVER report numbers computed from these files.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from ahis.asrs import taxonomy
from ahis.config import ROOT, load_config

# trigger (label, axis) -> [(implied label, axis, chance it is implied)]
PLANTED = {
    ("Fatigue", "human_factor"): [("Workload", "human_factor", .5), ("Deviation - Altitude", "anomaly", .5)],
    ("Workload", "human_factor"): [("Situational Awareness", "human_factor", .5)],
    ("Weather", "contributing_factor"): [("Inflight Event / Encounter", "anomaly", .6)],
    ("Staffing", "contributing_factor"): [("ATC Issue", "anomaly", .6), ("Workload", "human_factor", .4)],
    ("Procedure", "contributing_factor"): [("Deviation / Discrepancy - Procedural", "anomaly", .7)],
    ("Aircraft", "contributing_factor"): [("Aircraft Equipment", "anomaly", .8)],
}
HAZARD_OF = {"Deviation - Altitude": "altitude_track_deviation", "Deviation / Discrepancy - Procedural": "procedural_deviation",
             "Aircraft Equipment": "equipment_problem", "ATC Issue": "airspace_atc_conflict"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="data/processed/labels")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    tax = taxonomy.load_taxonomy()
    pool = [(lab, ax) for ax in ("anomaly", "contributing_factor", "human_factor") for lab in taxonomy.axis_labels(ax, tax)]
    rows, hrows = [], []
    for i in range(a.n):
        acn = str(900000 + i)
        chosen = {k: rng.uniform(.5, .95) for k in rng.sample(pool, 3)}
        for key in list(chosen):
            for lab, ax, p in PLANTED.get(key, []):
                if rng.random() < p:
                    chosen[(lab, ax)] = rng.uniform(.5, .95)
        for (lab, ax), pr in chosen.items():
            rows.append((acn, "2021-01", "R1", "train", ax, lab, round(pr, 3), 1))
            if lab in HAZARD_OF and rng.random() < .8:
                hrows.append((acn, "hazard", HAZARD_OF[lab], 1.0, 1))
        for lab, ax in rng.sample(pool, 2):  # low-probability noise rows, below the 0.5 line
            if (lab, ax) not in chosen:
                rows.append((acn, "2021-01", "R1", "train", ax, lab, round(rng.uniform(.05, .4), 3), 0))
    out = Path(ROOT / a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["acn", "month", "region", "split", "axis", "label", "prob", "predicted"]
    pd.DataFrame(rows, columns=cols).to_csv(out / "labels_long_STUB.csv", index=False)
    pd.DataFrame(hrows, columns=["acn", "axis", "label", "prob", "predicted"]).to_csv(out / "hazards_STUB.csv", index=False)
    print(f"wrote SYNTHETIC stubs to {out} (hazard categories: {load_config()['forecasting']['categories']})")


if __name__ == "__main__":
    main()
