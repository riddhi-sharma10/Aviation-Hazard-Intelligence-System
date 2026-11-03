import numpy as np
import pandas as pd

from ahis.forecasting import dataset as ds
from ahis.forecasting import features as ft

CFG = {
    "forecasting": {"target": {"window_months": 12, "k_sd": 1.0, "min_trailing_mean": 1.0},
                    "weather_traffic_lag_months": 1, "asrs_filing_lag_months": 6},
    "splits": {"val_end": "2021-12"},
    "sparsity": {"min_mean_reports_per_month": 2.0, "min_defined_months": 24, "min_viable_series": 1,
                 "min_viable_airports": 1, "min_pooled_test_positives": 1},
    "predictor": {"exclude_regions": ["Gone"], "count_windows": [3, 6]},
}
MONTHS = pd.period_range("2018-01", periods=60, freq="M")
REGIONS = ["East", "West", "Gone"]


def _inputs(seed=0):
    rng = np.random.default_rng(seed)
    cols = pd.MultiIndex.from_tuples([("East", "a"), ("East", "b"), ("West", "a"), ("Gone", "a")],
                                     names=["airport", "category"])
    wide = pd.DataFrame(rng.poisson(5, (60, 4)).astype(float), index=MONTHS, columns=cols)
    grid = [(r, str(m)) for r in REGIONS for m in MONTHS]
    weather = pd.DataFrame(grid, columns=["region", "month"]).assign(
        station="XXX", mean_max_temp_f=rng.normal(60, 10, len(grid)), days_precip=rng.integers(0, 20, len(grid)),
        n_days_observed=30)
    bts = pd.DataFrame(grid, columns=["region", "month"]).assign(
        n_flights=rng.integers(1000, 2000, len(grid)), pct_cancelled=rng.random(len(grid)))
    shares = pd.DataFrame(grid, columns=["region", "month"]).assign(
        n_reports=rng.integers(1, 30, len(grid)), cf_share_x=rng.random(len(grid)), hf_share_y=rng.random(len(grid)),
        gold_cf_share_x=rng.random(len(grid)), gold_hf_share_y=rng.random(len(grid)))
    shares = shares[~((shares["region"] == "East") & (shares["month"] == "2019-06"))]   # an undefined share
    data, _ = ds.build_dataset(wide, CFG)
    return data, wide, weather, bts, shares


def _build(inputs, **lags):
    data, wide, weather, bts, shares = inputs
    return ft.build_features(data, wide, weather, bts, shares, CFG, **lags)


def _perturbed(inputs, t):
    """Same inputs with everything a forecast for month t may NOT see replaced by garbage."""
    data, wide, weather, bts, shares = inputs
    p = pd.Period(t, "M")
    wide = wide.copy()
    wide.loc[wide.index >= p - 6] = 999.0                        # ASRS counts dated t-6 or later
    weather, bts, shares = weather.copy(), bts.copy(), shares.copy()
    wx_bad = weather["month"] >= t                               # weather and traffic dated t or later
    weather.loc[wx_bad, ["mean_max_temp_f", "days_precip"]] = -777.0
    bts.loc[bts["month"] >= t, ["n_flights", "pct_cancelled"]] = -777.0
    sh_cols = [c for c in shares.columns if "share" in c]
    shares.loc[shares["month"] >= str(p - 6), sh_cols] = -777.0  # shares dated t-6 or later
    return data, wide, weather, bts, shares


def _leaks(inputs, t, **lags):
    """True if month-t-and-earlier feature rows change when forbidden (later) inputs are replaced."""
    a, groups = _build(inputs, **lags)
    b, _ = _build(_perturbed(inputs, t), **lags)
    cols = sorted({c for g in groups.values() for c in g})
    mask = a["month"] <= t
    return not np.allclose(a.loc[mask, cols].to_numpy(float), b.loc[mask, cols].to_numpy(float), equal_nan=True)


def test_no_feature_uses_data_from_month_t_or_later():
    inputs = _inputs()
    for t in ["2019-09", "2020-04", "2021-02"]:
        assert not _leaks(inputs, t), f"feature for {t} depends on forbidden data"


def test_the_leakage_test_catches_broken_lags():
    inputs = _inputs()
    assert _leaks(inputs, "2020-04", weather_traffic_lag=0)      # same-month weather and traffic
    assert _leaks(inputs, "2020-04", asrs_lag=1)                 # filing lag forgotten
    assert _leaks(inputs, "2020-04", asrs_lag=6)                 # lag off by one month


def test_feature_values_come_from_the_right_months():
    inputs = _inputs()
    data, wide, weather, bts, shares = inputs
    f, _ = _build(inputs)
    row = f[(f["region"] == "East") & (f["category"] == "a") & (f["month"] == "2020-05")].iloc[0]
    wx = weather[(weather["region"] == "East") & (weather["month"] == "2020-04")]["mean_max_temp_f"].iloc[0]
    assert row["wx_mean_max_temp_f"] == wx                                                # t-1
    assert row["asrs_count_lag7"] == wide.loc[pd.Period("2019-10", "M"), ("East", "a")]   # t-7
    assert np.isclose(row["asrs_count_mean3_lag7"], wide.loc["2019-08":"2019-10", ("East", "a")].mean())
    sh = shares[(shares["region"] == "East") & (shares["month"] == "2019-10")]
    assert row["cf_share_x"] == sh["cf_share_x"].iloc[0]
    assert row["gold_cf_share_x"] == sh["gold_cf_share_x"].iloc[0]


def test_groups_are_nested_on_the_same_rows_and_have_no_target_or_current_count():
    f, g = _build(_inputs())
    assert set(g["A"]) < set(g["A+"]) < set(g["A++"]) and set(g["A+"]) < set(g["B"])
    assert set(g["A++"]) & set(g["B"]) == set(g["A+"]) | {"shares_missing"}        # gold and text columns differ
    for cols in g.values():
        assert "target" not in cols and "count" not in cols
    assert f[g["A+"]].notna().all().all()                         # no NaN in A or A+ on this grid


def test_excluded_regions_are_dropped():
    f, _ = _build(_inputs())
    assert "Gone" not in set(f["region"]) and set(f["region"]) == {"East", "West"}


def test_missing_shares_are_nan_with_one_shared_flag():
    f, g = _build(_inputs())
    # shares for East 2019-06 are undefined, so rows for month 2020-01 (t-7) get NaN and the flag
    hit = f[(f["region"] == "East") & (f["month"] == "2020-01")]
    assert (hit["shares_missing"] == 1.0).all() and hit[["cf_share_x", "gold_cf_share_x"]].isna().all().all()
    assert f.loc[f["shares_missing"] == 0, ["cf_share_x", "gold_cf_share_x"]].notna().all().all()
    assert "shares_missing" in g["A++"] and "shares_missing" in g["B"] and "shares_missing" not in g["A+"]


def test_exclude_override_keeps_a_region_and_drop_prefixes_removes_weather_everywhere():
    inputs = _inputs()
    f, g = _build(inputs, exclude_regions=[], drop_prefixes=("wx_",))
    assert set(f["region"]) == {"East", "West", "Gone"}                 # nothing excluded
    assert not any(c.startswith("wx_") for c in f.columns)
    assert all(not c.startswith("wx_") for cols in g.values() for c in cols)
    assert any(c.startswith("bts_") for c in g["A"])                    # traffic stays
    assert set(g["A"]) < set(g["A+"]) < set(g["A++"])                   # nesting survives the drop


def test_leakage_check_still_passes_without_weather_columns():
    inputs = _inputs()
    t = "2020-04"
    a, groups = _build(inputs, exclude_regions=[], drop_prefixes=("wx_",))
    b, _ = _build(_perturbed(inputs, t), exclude_regions=[], drop_prefixes=("wx_",))
    cols = sorted({c for cs in groups.values() for c in cs})
    mask = a["month"] <= t
    assert np.allclose(a.loc[mask, cols].to_numpy(float), b.loc[mask, cols].to_numpy(float), equal_nan=True)
