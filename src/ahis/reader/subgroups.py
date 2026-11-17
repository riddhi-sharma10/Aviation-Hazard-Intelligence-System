"""Phase 4 (feature 15, bias part): does the reader work equally well for different kinds of reports?

"Bias" here means a difference in reader quality between groups of reports, measured against the analysts' codes: by FAA region,
by year, by flight phase, by the kind of facility that filed it, and by report length. A group whose micro F1 is clearly lower
than the rest is one where the system's labels (and everything built on them) are less trustworthy. It does NOT measure
fairness towards people, and it cannot say whether the analysts' own codes are biased (only that the reader follows them).

Everything is computed from per-report true-positive / false-positive / false-negative counts, so micro F1 and its bootstrap
interval are cheap and exact. Groups are compared with "all other reports", with a bootstrap interval on the difference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PHASE_GROUPS = {
    "Ground": {"Taxi", "Parked"},
    "Takeoff and climb": {"Takeoff / Launch", "Initial Climb", "Climb", "Climb; Initial Climb"},
    "Cruise": {"Cruise"},
    "Descent, approach and landing": {"Descent", "Initial Approach", "Final Approach", "Landing"},
}


def phase_group(value) -> str:
    v = "" if pd.isna(value) else str(value)
    for name, members in PHASE_GROUPS.items():
        if v in members:
            return name
    return "Other or not stated"


def length_group(words: pd.Series) -> pd.Series:
    """Quartile bands of narrative length in words, so 'short' and 'long' mean the same thing in every table."""
    return pd.qcut(words, 4, labels=["shortest 25%", "short-middle", "long-middle", "longest 25%"]).astype(str)


def report_counts(gold: list[set], pred: list[set]) -> np.ndarray:
    """(n, 3) array of tp, fp, fn per report."""
    out = np.zeros((len(gold), 3), dtype=np.int64)
    for i, (g, p) in enumerate(zip(gold, pred)):
        g, p = set(g), set(p)
        out[i] = (len(g & p), len(p - g), len(g - p))
    return out


def micro_f1(counts: np.ndarray) -> float:
    tp, fp, fn = counts.sum(axis=0)
    return float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else float("nan")


def _boot_f1(counts: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    idx = rng.integers(0, len(counts), (n_boot, len(counts)))
    s = counts[idx].sum(axis=1)                                    # (n_boot, 3)
    den = 2 * s[:, 0] + s[:, 1] + s[:, 2]
    return np.where(den > 0, 2 * s[:, 0] / np.maximum(den, 1), np.nan)


def subgroup_table(counts: np.ndarray, groups: pd.Series, n_boot: int = 1000, seed: int = 0, min_n: int = 100) -> pd.DataFrame:
    """One row per group: n, micro F1 with a 95% interval, and the gap to all other reports with a 95% interval.

    `flag` is "lower" / "higher" when the gap's interval excludes 0 and the group has at least `min_n` reports; groups smaller
    than that are listed but never flagged.
    """
    rng = np.random.default_rng(seed)
    g = groups.to_numpy()
    rows = []
    for name in sorted(set(g), key=str):
        m = g == name
        c_in, c_out = counts[m], counts[~m]
        f_in = micro_f1(c_in)
        row = {"group": name, "n": int(m.sum()), "micro_f1": f_in}
        if len(c_in) == 0 or len(c_out) == 0:
            rows.append({**row, "lo": np.nan, "hi": np.nan, "gap": np.nan, "gap_lo": np.nan, "gap_hi": np.nan, "flag": ""})
            continue
        b_in, b_out = _boot_f1(c_in, n_boot, rng), _boot_f1(c_out, n_boot, rng)
        gap = b_in - b_out
        lo, hi = np.nanquantile(b_in, [0.025, 0.975])
        glo, ghi = np.nanquantile(gap, [0.025, 0.975])
        flag = ""
        if len(c_in) >= min_n:
            flag = "lower" if ghi < 0 else "higher" if glo > 0 else ""
        rows.append({**row, "lo": float(lo), "hi": float(hi), "gap": float(f_in - micro_f1(c_out)),
                     "gap_lo": float(glo), "gap_hi": float(ghi), "flag": flag})
    return pd.DataFrame(rows)
