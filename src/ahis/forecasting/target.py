"""The forecasting target: "is this airport-month elevated for this hazard category?"

Definition (PROPOSED, decision D-4): month t is elevated if
    count_t > mean(count_{t-12..t-1}) + k * sd(count_{t-12..t-1})
where the mean/sd use ONLY the previous window months. Nothing from month t or later is used,
so the label never leaks the future.

The target is left undefined (NaN) when there are fewer than `window` months of history or when
the trailing mean is below `min_trailing_mean`. Undefined months are excluded from training and
evaluation instead of being counted as "not elevated".
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def elevated_flags(counts: pd.DataFrame | pd.Series, window: int = 12, k_sd: float = 1.0,
                   min_trailing_mean: float = 1.0) -> pd.DataFrame | pd.Series:
    """Return 1.0 (elevated), 0.0 (not elevated) or NaN (undefined), same shape as `counts`.

    `counts` is indexed by consecutive months (oldest first), one column per series.
    """
    was_series = isinstance(counts, pd.Series)
    wide = counts.to_frame() if was_series else counts
    roll = wide.rolling(window, min_periods=window)
    mean = roll.mean().shift(1)
    sd = roll.std(ddof=1).shift(1)
    flag = (wide > (mean + k_sd * sd)).astype(float)
    defined = mean.notna() & (mean >= min_trailing_mean)
    out = flag.where(defined)
    return out.iloc[:, 0] if was_series else out


def complete_month_grid(start: str, end: str) -> pd.PeriodIndex:
    """All months from start to end inclusive. A month with no reports is a 0, not a gap."""
    return pd.period_range(start=start, end=end, freq="M")
