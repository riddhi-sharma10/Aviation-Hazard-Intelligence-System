"""Gold labels and the locked Phase 1 splits (decision D-10).

    train  month <= splits.train_end        TF-IDF training, few-shot pool, keyword-rule writing
    val    train_end < month <= val_end     TF-IDF threshold tuning; the LLM dev set is drawn from here
    test   val_end < month <= date_range.end   the 500-report eval set is drawn from here

The dev and eval ACN lists are written once to configs/eval_sets/ and committed, so every
teammate scores against exactly the same reports. Nothing may be tuned on the eval set.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..asrs import taxonomy
from ..config import resolve
from ..eval import splits

AXES = ["anomaly", "contributing_factor", "primary_problem", "human_factor"]
# clean-table column name differs from the axis name for three of the four axes
GOLD_COLUMN = {"anomaly": "anomaly", "contributing_factor": "contributing_factors",
               "primary_problem": "primary_problem", "human_factor": "human_factors"}


def gold_labels(row, tax: dict | None = None) -> dict[str, set[str]]:
    """Canonical gold labels for one clean-table row, per axis."""
    tax = tax or taxonomy.load_taxonomy()
    return {axis: taxonomy.canonicalize(axis, row[GOLD_COLUMN[axis]], tax) for axis in AXES}


def usable(df: pd.DataFrame) -> pd.DataFrame:
    """Reports that can be scored: a parsable month and a non-empty narrative."""
    return df[(df["month"] != "") & (df["narrative"].str.strip() != "")]


def split_frames(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train, val, test). Test stops at date_range.end so partial filing-lag months stay out."""
    df = usable(df)
    tr, va, te = splits.time_split(df, "month", cfg["splits"]["train_end"], cfg["splits"]["val_end"])
    te = te[te["month"] <= cfg["data"]["date_range"]["end"]]
    return tr, va, te


def sample_sets(df: pd.DataFrame, cfg: dict) -> dict[str, list[str]]:
    """Draw the dev set (from val) and eval set (from test). Deterministic given the config seed."""
    _, va, te = split_frames(df, cfg)
    seed = cfg["extraction"]["random_seed"]
    dev = va.sample(n=min(cfg["extraction"]["dev_set_size"], len(va)), random_state=seed)
    ev = te.sample(n=min(cfg["extraction"]["eval_set_size"], len(te)), random_state=seed)
    splits.assert_disjoint("acn", dev, ev)
    return {"dev": sorted(dev["acn"].astype(str)), "eval": sorted(ev["acn"].astype(str))}


def sets_dir(cfg: dict) -> Path:
    return resolve(cfg["extraction"]["sets_dir"])


def write_sets(sets: dict[str, list[str]], cfg: dict, overwrite: bool = False) -> None:
    d = sets_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    for name, acns in sets.items():
        p = d / f"{name}_acns.txt"
        if p.exists() and not overwrite:
            raise FileExistsError(f"{p} already exists - the sets are locked. Pass overwrite=True only "
                                  "with a decisions.md entry explaining why.")
        p.write_text("\n".join(acns) + "\n", encoding="utf-8")


def read_set(name: str, cfg: dict) -> list[str]:
    p = sets_dir(cfg) / f"{name}_acns.txt"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found - run scripts/make_eval_sets.py first.")
    return [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def frame_for(df: pd.DataFrame, acns: list[str]) -> pd.DataFrame:
    """Rows for the given ACNs, in the given order. Raises if any ACN is missing."""
    by = df.assign(acn=df["acn"].astype(str)).set_index("acn")
    missing = [a for a in acns if a not in by.index]
    if missing:
        raise KeyError(f"{len(missing)} ACN(s) not in the clean table, e.g. {missing[:3]}")
    return by.loc[acns].reset_index()
