"""Phase 4: autoencoder anomaly score on weather and traffic, used as one extra feature (ablation).

Idea: a small autoencoder learns what a normal region-month of weather and traffic looks like. A month it
reconstructs badly (large squared error) is unusual for that region and time of year, which might matter for
hazard reports. The score is ONE number per (region, month).

No future leakage, by construction:
  * the score for month s comes from a model fitted ONLY on months before s (an expanding window), and the
    per-region standardisation uses only those months too; month s's own vector is only scored, never trained on;
  * the feature for forecast month t is the score of month t-1 (the weather/traffic lag of D-8), so it uses weather
    and traffic through t-1 and a model fitted on months up to t-2;
  * the first `min_history` months of a region get no score (NaN); the model pipeline imputes on the training fold.
An in-sample score would be too low on the months the model saw and too high afterwards, which is why the
expanding window is used instead of one fit on the whole training period.

The autoencoder is sklearn's MLPRegressor trained to reproduce its input (CPU only, a few seconds in total).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

from .features import _lagged, _period

AE_COL = "ae_score"


def region_month_matrix(weather: pd.DataFrame, bts: pd.DataFrame) -> pd.DataFrame:
    """One row per (region, month) with the numeric weather and traffic columns (wx_, bts_ prefixes)."""
    wcols = [c for c in weather.columns if c not in ("station", "region", "month", "n_days_observed")]
    bcols = [c for c in bts.columns if c not in ("region", "month")]
    w = weather[["region", "month"] + wcols].rename(columns={c: f"wx_{c}" for c in wcols})
    b = bts[["region", "month"] + bcols].rename(columns={c: f"bts_{c}" for c in bcols})
    return w.merge(b, on=["region", "month"], how="inner").sort_values(["month", "region"]).reset_index(drop=True)


def expanding_scores(X: pd.DataFrame, min_history: int = 24, hidden: tuple[int, ...] = (8, 3, 8),
                     seed: int = 42, max_iter: int = 600) -> pd.DataFrame:
    """Reconstruction error of every (region, month) from a model fitted on earlier months only.

    Returns region, month, ae_score. A region's months before its `min_history`-th month get NaN.
    """
    feats = [c for c in X.columns if c not in ("region", "month")]
    X = X.copy()
    X["_p"] = _period(X["month"]).map(lambda p: p.ordinal)
    X["_moy"] = _period(X["month"]).dt.month
    months = sorted(X["_p"].unique())
    out = []
    for s in months:
        hist = X[X["_p"] < s]
        if hist.empty:
            continue
        # per-region mean/std from history only; standardise history and the month being scored with them
        stats = hist.groupby("region")[feats].agg(["mean", "std"])
        cur = X[X["_p"] == s]
        cur = cur[cur["region"].map(hist.groupby("region").size()).fillna(0) >= min_history]
        if cur.empty:
            continue

        def z(df: pd.DataFrame) -> np.ndarray:
            mu = np.vstack([stats.loc[r, (slice(None), "mean")].to_numpy(float) for r in df["region"]])
            sd = np.vstack([stats.loc[r, (slice(None), "std")].to_numpy(float) for r in df["region"]])
            vec = (df[feats].to_numpy(float) - mu) / np.where(sd > 1e-9, sd, 1.0)
            vec = np.nan_to_num(vec, nan=0.0)                      # a missing value is "average" for that region
            seas = np.column_stack([np.sin(2 * np.pi * df["_moy"] / 12), np.cos(2 * np.pi * df["_moy"] / 12)])
            return np.hstack([vec, seas])

        h = hist[hist["region"].map(hist.groupby("region").size()) >= min_history]
        Zh, Zc = z(h), z(cur)
        ae = MLPRegressor(hidden_layer_sizes=hidden, activation="tanh", alpha=1e-2, max_iter=max_iter,
                          random_state=seed).fit(Zh, Zh)
        err = ((ae.predict(Zc) - Zc) ** 2).mean(axis=1)
        out.append(pd.DataFrame({"region": cur["region"].to_numpy(), "month": cur["month"].to_numpy(),
                                 AE_COL: err}))
    scores = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["region", "month", AE_COL])
    return X[["region", "month"]].merge(scores, on=["region", "month"], how="left")


def add_ae_feature(frame: pd.DataFrame, groups: dict[str, list[str]], scores: pd.DataFrame, lag: int,
                   base_groups: tuple[str, ...] = ("A", "A+", "B")) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Add the lagged score as a column and a `<group>_ae` group (group + ae_score) for each base group.

    The score of month t-lag answers for row month t, matched on region.
    """
    lagged = _lagged(frame, scores, lag, [AE_COL], "")
    frame = pd.concat([frame.reset_index(drop=True), lagged.reset_index(drop=True)], axis=1)
    new = dict(groups)
    for g in base_groups:
        new[f"{g}_ae"] = groups[g] + [AE_COL]
    return frame, new
