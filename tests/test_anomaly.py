import numpy as np
import pandas as pd

from ahis.forecasting import anomaly as an
from ahis.forecasting import features as ft

MONTHS = [str(m) for m in pd.period_range("2018-01", periods=60, freq="M")]


def _matrix(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for r in ("East", "West"):
        for m in MONTHS:
            rows.append({"region": r, "month": m, "wx_t": rng.normal(60, 10), "wx_p": rng.normal(3, 1),
                         "bts_n": rng.normal(1000, 100)})
    return pd.DataFrame(rows)


def test_no_score_before_min_history_and_scores_after():
    s = an.expanding_scores(_matrix(), min_history=24, max_iter=50)
    first = s.dropna(subset=[an.AE_COL])["month"].min()
    assert first == MONTHS[24]
    assert s[s["month"] < MONTHS[24]][an.AE_COL].isna().all()


def test_score_of_month_s_ignores_later_months():
    X = _matrix()
    a = an.expanding_scores(X, min_history=24, max_iter=50)
    Y = X.copy()
    late = Y["month"] > MONTHS[40]
    Y.loc[late, ["wx_t", "wx_p", "bts_n"]] = 1e6                    # garbage from month 41 on
    b = an.expanding_scores(Y, min_history=24, max_iter=50)
    keep = a["month"] <= MONTHS[40]
    pd.testing.assert_series_equal(a.loc[keep, an.AE_COL].reset_index(drop=True),
                                   b.loc[keep, an.AE_COL].reset_index(drop=True))


def test_outlier_month_scores_high():
    X = _matrix()
    X.loc[(X["region"] == "East") & (X["month"] == MONTHS[50]), "wx_t"] = 200.0
    s = an.expanding_scores(X, min_history=24, max_iter=200).set_index(["region", "month"])[an.AE_COL]
    normal = s.loc["East"].loc[MONTHS[45]:MONTHS[49]].mean()
    assert s.loc[("East", MONTHS[50])] > 3 * normal


def test_feature_lag_and_groups():
    X = _matrix()
    scores = an.expanding_scores(X, min_history=24, max_iter=50)
    frame = pd.DataFrame({"region": ["East", "East"], "category": ["a", "a"], "month": [MONTHS[40], MONTHS[41]],
                          "target": [0, 1], "f": [1.0, 2.0]})
    groups = {"A": ["f"], "A+": ["f"], "A++": ["f"], "B": ["f"]}
    out, g = an.add_ae_feature(frame, groups, scores, lag=1)
    expect = scores.set_index(["region", "month"])[an.AE_COL]
    assert out.loc[0, an.AE_COL] == expect.loc[("East", MONTHS[39])]      # row t uses the score of t-1
    assert g["A_ae"] == ["f", an.AE_COL] and g["B_ae"] == ["f", an.AE_COL]
    assert set(g["A+_ae"]) > set(g["A+"])


def test_lagged_score_unchanged_by_data_from_month_t_onward():
    X = _matrix()
    t = MONTHS[45]
    frame = pd.DataFrame({"region": ["East"], "category": ["a"], "month": [t], "target": [0]})
    a, _ = an.add_ae_feature(frame, {"A": [], "A+": [], "B": []}, an.expanding_scores(X, 24, max_iter=50), 1)
    Y = X.copy()
    Y.loc[Y["month"] >= t, ["wx_t", "wx_p", "bts_n"]] = 1e6
    b, _ = an.add_ae_feature(frame, {"A": [], "A+": [], "B": []}, an.expanding_scores(Y, 24, max_iter=50), 1)
    assert a.loc[0, an.AE_COL] == b.loc[0, an.AE_COL]
