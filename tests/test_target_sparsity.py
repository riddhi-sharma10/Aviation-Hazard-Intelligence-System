import numpy as np
import pandas as pd

from ahis.forecasting import sparsity as sp
from ahis.forecasting.target import complete_month_grid, elevated_flags


def test_elevated_flags_basic():
    s = pd.Series([5.0] * 12 + [20.0, 5.0, 5.0])
    f = elevated_flags(s, window=12, k_sd=1.0, min_trailing_mean=1.0)
    assert f.iloc[:12].isna().all()          # not enough history yet
    assert f.iloc[12] == 1.0                 # 20 vs trailing mean 5, sd 0
    assert f.iloc[13] == 0.0                 # 5 vs a window that now includes the 20


def test_flags_never_use_the_future():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.poisson(5, size=40).astype(float))
    b = a.copy()
    b.iloc[25:] = 999.0                      # change only the future
    fa, fb = elevated_flags(a), elevated_flags(b)
    pd.testing.assert_series_equal(fa.iloc[:25], fb.iloc[:25])


def test_min_trailing_mean_leaves_sparse_months_undefined():
    s = pd.Series([0.0] * 12 + [1.0] * 3)
    f = elevated_flags(s, window=12, k_sd=1.0, min_trailing_mean=1.0)
    assert f.isna().all()


def test_flags_on_dataframe():
    df = pd.DataFrame({"x": [5.0] * 12 + [20.0], "y": [0.0] * 13})
    f = elevated_flags(df)
    assert f["x"].iloc[12] == 1.0 and np.isnan(f["y"].iloc[12])


def test_complete_month_grid_includes_empty_months():
    g = complete_month_grid("2020-01", "2020-12")
    assert len(g) == 12 and str(g[0]) == "2020-01" and str(g[-1]) == "2020-12"


def make_reports():
    rows = []
    for m in pd.period_range("2020-01", "2021-12", freq="M"):
        for _ in range(6):                                   # busy airport: 6/month in one category
            rows.append({"airport": "AAA", "airport_resolved": True, "month": str(m), "hazard_categories": ["cat1"]})
    rows.append({"airport": "BBB", "airport_resolved": True, "month": "2020-03", "hazard_categories": ["cat1", "cat2"]})
    rows.append({"airport": "ZZZ", "airport_resolved": False, "month": "2020-03", "hazard_categories": ["cat1"]})
    return pd.DataFrame(rows)


def test_monthly_counts_zero_fills_and_ignores_unresolved():
    wide = sp.monthly_counts(make_reports(), ["cat1", "cat2"], "2020-01", "2021-12", top_n=None)
    assert ("ZZZ", "cat1") not in wide.columns
    assert wide.shape[0] == 24
    assert (wide[("AAA", "cat1")] == 6).all()
    assert wide[("BBB", "cat1")].sum() == 1 and wide[("BBB", "cat2")].sum() == 1
    assert wide.loc[pd.Period("2020-04", "M"), ("BBB", "cat1")] == 0     # empty month is 0, not missing


def test_feasibility_go_and_no_go():
    wide = sp.monthly_counts(make_reports(), ["cat1", "cat2"], "2020-01", "2021-12", top_n=None)
    target = {"window_months": 12, "k_sd": 1.0, "min_trailing_mean": 1.0}
    summary = sp.series_summary(wide, target, test_start="2021-07")
    row = summary[(summary.airport == "AAA") & (summary.category == "cat1")].iloc[0]
    assert row["mean_per_month"] == 6 and row["defined_months"] == 12

    lenient = {"min_mean_reports_per_month": 2, "min_defined_months": 6, "min_viable_series": 1,
               "min_viable_airports": 1, "min_pooled_test_positives": 0}
    assert sp.evaluate_feasibility(summary, lenient)["verdict"] == "GO"
    strict = dict(lenient, min_viable_series=5)
    res = sp.evaluate_feasibility(summary, strict)
    assert res["verdict"] == "NO-GO" and res["checks"]["viable_series"][2] is False


def test_coverage_stats():
    c = sp.coverage_stats(make_reports().assign(hazard_categories=lambda d: d["hazard_categories"]))
    assert c["reports"] == 146 and c["airport_resolved"] == 145      # 24 months x 6 + BBB + ZZZ
