"""Write small FAKE versions of the two Phase 2 label files so P2 and P3 can code against the real columns.

    python scripts/make_label_stubs.py

Writes data/processed/labels/labels_long_STUB.csv and region_month_shares_STUB.csv. The values are random:
never report a number computed from them. ACNs start with 9 (the project's marker for synthetic data).
The real files come from scripts/label_corpus.py and have the same columns.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.asrs import taxonomy  # noqa: E402
from ahis.data import airports  # noqa: E402
from ahis.reader import data, labelling  # noqa: E402

N_REPORTS = 8
MONTHS = [str(p) for p in pd.period_range("2022-01", "2023-12", freq="M")]
REGIONS = [r for r in airports.FAA_REGIONS if r != "Alaskan"]


def main() -> None:
    rng = np.random.default_rng(0)
    labels = {ax: taxonomy.axis_labels(ax) for ax in data.AXES}
    out = ROOT / "data" / "processed" / "labels"
    out.mkdir(parents=True, exist_ok=True)

    # labels_long: a few dozen fake reports; random sparse probabilities per label
    meta = pd.DataFrame({"acn": [f"9{i:06d}" for i in range(N_REPORTS)],
                         "month": rng.choice(MONTHS, N_REPORTS), "region": rng.choice(REGIONS, N_REPORTS)})
    meta["split"] = np.where(meta["month"] <= "2022-12", "train", "val")
    scores = {}
    for ax, labs in labels.items():
        P = rng.random((N_REPORTS, len(labs))) ** 4
        if ax == "primary_problem":
            Y = P == P.max(1, keepdims=True)
        else:
            Y = P >= 0.4
        scores[ax] = (P, Y)
    long = labelling.to_long(meta, scores, labels)
    long.to_csv(out / "labels_long_STUB.csv", index=False)

    # region_month_shares: same columns as the real file, random values
    grid = pd.MultiIndex.from_product([REGIONS, MONTHS], names=["region", "month"]).to_frame(index=False)
    n = len(grid)
    cols = {}
    for prefix in ("", "gold_"):
        cols.update(labelling.share_columns({ax: rng.random((n, len(labels[ax]))) ** 3 for ax in labelling.SHARE_AXES},
                                            labels, prefix=prefix))
    shares = pd.concat([grid, pd.Series(rng.integers(3, 40, n), name="n_reports"), pd.DataFrame(cols)], axis=1)
    shares.to_csv(out / "region_month_shares_STUB.csv", index=False)
    print(f"wrote {len(long)} rows to labels_long_STUB.csv and {len(shares)} rows x {shares.shape[1]} cols to "
          f"region_month_shares_STUB.csv in {out}")


if __name__ == "__main__":
    main()
