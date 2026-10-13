"""Time-based splits. Nothing here ever shuffles across time.

Months are strings like "2023-05", which sort correctly as plain text.
"""

from __future__ import annotations

from typing import Iterator, Sequence

import pandas as pd


def time_split(df: pd.DataFrame, month_col: str, train_end: str, val_end: str):
    """train: month <= train_end; val: train_end < month <= val_end; test: month > val_end."""
    m = df[month_col].astype(str)
    return df[m <= train_end], df[(m > train_end) & (m <= val_end)], df[m > val_end]


def rolling_origin(months: Sequence[str], initial_train: int, horizon: int = 1, step: int = 1,
                   embargo: int = 0) -> Iterator[tuple[list[str], list[str]]]:
    """Yield (train_months, test_months) pairs, rolling forward through time.

    embargo: number of most recent months left OUT of training before each test window. Use it to
    mimic ASRS filing lag (reports for recent months are incomplete), see decision D-8.
    """
    ms = sorted(months)
    for i in range(initial_train, len(ms) - horizon + 1, step):
        train = ms[: i - embargo] if embargo else ms[:i]
        if not train:
            continue
        yield train, ms[i: i + horizon]


def assert_time_ordered(train_months: Sequence[str], test_months: Sequence[str]) -> None:
    if max(train_months) >= min(test_months):
        raise AssertionError("Leakage: training months overlap or come after test months.")


def assert_disjoint(id_col: str, *frames: pd.DataFrame) -> None:
    """Raise if any report id appears in more than one split (train/val/test/few-shot pool)."""
    seen: set = set()
    for f in frames:
        ids = set(f[id_col])
        overlap = seen & ids
        if overlap:
            raise AssertionError(f"{len(overlap)} ids appear in more than one split, e.g. {sorted(overlap)[:3]}")
        seen |= ids


def fewshot_pool(train_df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Sample few-shot examples from the TRAIN split only, so they can never leak test reports."""
    return train_df.sample(n=min(n, len(train_df)), random_state=seed)
