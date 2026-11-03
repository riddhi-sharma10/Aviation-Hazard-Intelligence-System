import numpy as np
import pandas as pd

from ahis.forecasting import dataset as ds

CFG = {
    "forecasting": {"target": {"window_months": 12, "k_sd": 1.0, "min_trailing_mean": 1.0}},
    "splits": {"val_end": "2020-12"},
    "sparsity": {"min_mean_reports_per_month": 2.0, "min_defined_months": 24,
                 "min_viable_series": 1, "min_viable_airports": 1, "min_pooled_test_positives": 1},
}


def _wide(seed=0, months=60):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2018-01", periods=months, freq="M")
    cols = pd.MultiIndex.from_tuples(
        [("East", "a"), ("West", "a"), ("Thin", "a")], names=["airport", "category"])
    wide = pd.DataFrame({
        ("East", "a"): rng.poisson(6, months), ("West", "a"): rng.poisson(4, months),
        ("Thin", "a"): rng.poisson(0.2, months)}, index=idx, dtype=float)
    wide.columns = cols
    return wide


def test_only_viable_series_and_no_undefined_targets():
    data, viable = ds.build_dataset(_wide(), CFG)
    assert set(data["region"]) == {"East", "West"}          # Thin is too sparse
    assert len(viable) == 2
    assert data["target"].isin([0, 1]).all()
    assert data.groupby("region")["month"].min().eq("2019-01").all()


def test_month_grid_has_no_gaps_and_zero_months_stay_in_counts():
    wide = _wide()
    wide.loc[pd.Period("2020-03", "M"), ("East", "a")] = 0.0
    data, _ = ds.build_dataset(wide, CFG)
    east = data[data["region"] == "East"]
    expected = pd.period_range(east["month"].iloc[0], east["month"].iloc[-1], freq="M").astype(str)
    assert list(east["month"]) == list(expected)
    assert east.loc[east["month"] == "2020-03", "count"].iloc[0] == 0


def test_target_for_month_t_ignores_later_counts():
    wide = _wide()
    data_a, _ = ds.build_dataset(wide, CFG)
    changed = wide.copy()
    changed.loc[changed.index >= pd.Period("2021-01", "M")] = 999.0
    data_b, _ = ds.build_dataset(changed, CFG)
    a = data_a[data_a["month"] < "2021-01"].reset_index(drop=True)
    b = data_b[data_b["month"] < "2021-01"].reset_index(drop=True)
    pd.testing.assert_series_equal(a["target"], b["target"])


def test_k_sd_override_changes_target_not_series_definition_keys():
    wide = _wide()
    lo, _ = ds.build_dataset(wide, CFG, k_sd=0.5)
    hi, _ = ds.build_dataset(wide, CFG, k_sd=1.5)
    assert lo["target"].sum() > hi["target"].sum()           # a lower bar flags more months


def test_base_rates_pooled_row_matches_sum():
    data, _ = ds.build_dataset(_wide(), CFG)
    rates = ds.base_rates(data, "2021-01")
    per = rates.drop(index=("ALL", "ALL"))
    assert rates.loc[("ALL", "ALL"), "positives"] == per["positives"].sum()
    assert rates.loc[("ALL", "ALL"), "test_positives"] == per["test_positives"].sum()
    assert 0.0 < rates.loc[("ALL", "ALL"), "base_rate"] < 1.0


def test_months_with_trailing_mean_below_minimum_are_dropped():
    idx = pd.period_range("2018-01", periods=60, freq="M")
    counts = np.array([0.0] * 12 + [10.0] * 48)      # overall mean 8, but the first windows are empty
    wide = pd.DataFrame({("East", "a"): counts}, index=idx)
    wide.columns = pd.MultiIndex.from_tuples([("East", "a")], names=["airport", "category"])
    data, viable = ds.build_dataset(wide, CFG)
    assert len(viable) == 1
    # Month 13 (2019-01) has 12 months of history, but its trailing mean is 0 < 1.0, so it is undefined.
    assert "2019-01" not in set(data["month"])
    assert data["month"].min() > "2019-01"


def test_build_counts_pools_regions_fills_empty_months_and_counts_each_category():
    cfg = {"data": {"date_range": {"start": "2020-01", "end": "2020-04"}},
           "forecasting": {"categories": ["a", "b"]}}
    df = pd.DataFrame({
        "airport": ["ORD", "ORD", "DEN", "ZZZ", "ORD"],
        "airport_resolved": [True, True, True, False, True],
        "month": ["2020-01", "2020-01", "2020-03", "2020-02", "2019-12"],   # last one is out of range
        "hazard_categories": [["a"], ["a", "b"], ["b"], ["a"], ["a"]],
    })
    wide = ds.build_counts(df, cfg)
    assert [str(m) for m in wide.index] == ["2020-01", "2020-02", "2020-03", "2020-04"]   # no gaps
    ord_region = [c[0] for c in wide.columns if c[1] == "a"][0]
    assert wide.loc[pd.Period("2020-01", "M"), (ord_region, "a")] == 2     # both ORD reports hit "a"
    assert wide.loc[pd.Period("2020-01", "M"), (ord_region, "b")] == 1     # one report maps to two categories
    assert wide.loc[pd.Period("2020-02", "M")].sum() == 0                  # unresolved airport is ignored
    assert wide.sum().sum() == 4                                           # out-of-range month excluded
