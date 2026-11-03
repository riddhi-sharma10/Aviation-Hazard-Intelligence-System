import numpy as np
import pandas as pd
import pytest

from ahis.forecasting import backtest as bt
from ahis.forecasting import models

MONTHS = [str(m) for m in pd.period_range("2019-01", "2024-12", freq="M")]
COLS = ["x1", "x2", "x3"]


def _frame(seed=0, signal=2.0, n_series=3):
    """Synthetic frame for testing the harness only. x1 carries signal, x2 and x3 are noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_series):
        for m in MONTHS:
            x = rng.normal(size=3)
            p = 1 / (1 + np.exp(-(signal * x[0] - 1.5)))
            rows.append({"region": f"R{s}", "category": "c", "month": m, "x1": x[0], "x2": x[1], "x3": x[2],
                         "target": int(rng.random() < p)})
    return pd.DataFrame(rows)


def test_expand_grid_combines_fixed_and_grid():
    grid = models.expand_grid({"fixed": {"max_iter": 50}, "grid": {"max_depth": [2, 3], "learning_rate": [0.1]}})
    assert grid == [{"max_iter": 50, "max_depth": 2, "learning_rate": 0.1},
                    {"max_iter": 50, "max_depth": 3, "learning_rate": 0.1}]
    assert models.expand_grid({"fixed": {"a": 1}}) == [{"a": 1}]


@pytest.mark.parametrize("model", ["logreg", "hgb"])
def test_models_find_real_signal(model):
    p = bt.backtest(_frame(), COLS, model, None, "2023-01", "2024-12", embargo=6)
    s = bt.score(p).iloc[0]
    assert s["roc_auc"] > 0.7 and s["pr_auc"] > s["base_rate"]


@pytest.mark.parametrize("model", ["logreg", "hgb"])
def test_shuffled_labels_score_about_the_base_rate(model):
    f = _frame(seed=1)
    f["target"] = np.random.default_rng(5).permutation(f["target"].to_numpy())   # destroy any relation to x
    s = bt.score(bt.backtest(f, COLS, model, None, "2023-01", "2024-12", embargo=6)).iloc[0]
    assert 0.4 < s["roc_auc"] < 0.6
    assert s["pr_auc"] < s["base_rate"] + 0.12


def test_every_fold_ends_exactly_embargo_plus_one_month_before_the_test_month(monkeypatch):
    f = _frame()
    last_train = []
    real = models.make_model

    class Spy:
        def __init__(self, inner):
            self.inner = inner

        def fit(self, X, y):
            last_train.append(f.loc[X.index, "month"].max())
            return self.inner.fit(X, y)

    monkeypatch.setattr(bt, "make_model", lambda name, params, seed: Spy(real(name, params, seed)))
    p = bt.backtest(f, COLS, "logreg", None, "2023-01", "2023-12", embargo=6)
    test_months = sorted(p["month"].unique())
    assert len(last_train) == len(test_months) == 12
    for tm, lt in zip(test_months, last_train):
        assert pd.Period(tm, "M").ordinal - pd.Period(lt, "M").ordinal == 7    # t-1-embargo is the last month used


@pytest.mark.parametrize("model", ["logreg", "hgb"])
def test_prediction_for_month_t_ignores_later_rows_and_embargoed_labels(model):
    f = _frame(seed=3)
    t = "2023-06"
    base = bt.backtest(f, COLS, model, None, t, t, embargo=6)
    changed = f.copy()
    rng = np.random.default_rng(9)
    later = changed["month"] > t
    changed.loc[later, COLS] = rng.normal(size=(int(later.sum()), 3)) * 50
    changed.loc[later, "target"] = 1 - changed.loc[later, "target"]
    # labels of months t-6 .. t-1 were not complete at forecast time, so they must not matter either
    emb = (changed["month"] >= str(pd.Period(t, "M") - 6)) & (changed["month"] < t)
    changed.loc[emb, "target"] = 1 - changed.loc[emb, "target"]
    after = bt.backtest(changed, COLS, model, None, t, t, embargo=6)
    # the test month's own features are unchanged, only its inputs from the future differ
    np.testing.assert_allclose(base["prob"].to_numpy(), after["prob"].to_numpy())


def test_nonconsecutive_months_are_rejected():
    f = _frame()
    f = f[f["month"] != "2022-03"]
    with pytest.raises(ValueError):
        bt.backtest(f, COLS, "logreg", None, "2023-01", "2023-03", embargo=6)


def test_select_params_uses_val_months_only_and_picks_lowest_brier():
    f = _frame(seed=4)
    best, table = bt.select_params(f, COLS, "logreg", {"grid": {"C": [1e-4, 1.0]}}, "2022-01", "2022-12", embargo=6)
    assert len(table) == 2 and best["C"] == table.sort_values("val_brier").iloc[0]["C"]
    # changing test-period rows (after the val window) cannot change the choice or the table
    g = f.copy()
    g.loc[g["month"] > "2022-12", "target"] = 1
    best2, table2 = bt.select_params(g, COLS, "logreg", {"grid": {"C": [1e-4, 1.0]}}, "2022-01", "2022-12", embargo=6)
    assert best2 == best and np.allclose(table["val_brier"], table2["val_brier"])


def test_score_known_example_and_groups():
    p = pd.DataFrame({"region": ["a", "a", "b", "b"], "category": ["c"] * 4, "month": ["2024-01"] * 4,
                      "target": [1, 0, 1, 0], "prob": [0.9, 0.1, 0.4, 0.6]})
    pooled = bt.score(p).iloc[0]
    assert pooled["n"] == 4 and pooled["positives"] == 2 and pooled["base_rate"] == 0.5
    assert np.isclose(pooled["brier"], np.mean([0.01, 0.01, 0.36, 0.36]))
    by = bt.score(p, by="region")
    assert by.loc["a", "roc_auc"] == 1.0 and by.loc["b", "roc_auc"] == 0.0


def test_score_returns_nan_auc_when_one_class_only():
    p = pd.DataFrame({"target": [0, 0, 0], "prob": [0.1, 0.2, 0.3]})
    s = bt.score(p).iloc[0]
    assert np.isnan(s["pr_auc"]) and np.isnan(s["roc_auc"]) and s["base_rate"] == 0.0


def test_baselines_use_only_labels_known_at_forecast_time():
    f = _frame(seed=6)
    base = bt.baseline_predictions(f, "2023-01", "2023-12", embargo=6)
    row = base[(base["region"] == "R0") & (base["month"] == "2023-09")].iloc[0]
    known = f[(f["region"] == "R0") & (f["month"] == "2023-02")]["target"].iloc[0]    # t-7
    assert row["persistence"] == known
    train = f[f["month"] <= "2023-02"]
    assert np.isclose(row["base_rate_global"], train["target"].mean())
    assert np.isclose(row["base_rate_series"], train[train["region"] == "R0"]["target"].mean())


def test_select_params_returns_params_with_their_original_types():
    f = _frame(seed=2)
    best, _ = bt.select_params(f, COLS, "hgb", {"fixed": {"max_iter": 20}, "grid": {"max_depth": [2, 3]}},
                               "2022-01", "2022-06", embargo=6)
    assert isinstance(best["max_depth"], int) and isinstance(best["max_iter"], int)


def test_bootstrap_scores_interval_contains_the_point_estimate_and_resamples_whole_months():
    f = _frame(seed=8)
    p = bt.backtest(f, COLS, "logreg", None, "2023-01", "2024-12", embargo=6)
    point = bt.score(p).iloc[0]
    ci = bt.bootstrap_scores(p, n_boot=300, seed=1)
    for k in ("pr_auc", "roc_auc", "brier"):
        lo, hi = ci[k]
        assert lo <= point[k] <= hi and hi - lo > 0
    # same seed, same interval
    assert bt.bootstrap_scores(p, n_boot=300, seed=1) == ci


def test_bootstrap_scores_skips_single_class_resamples():
    p = pd.DataFrame({"month": ["2024-01"] * 3 + ["2024-02"] * 3, "target": [0, 0, 0, 1, 0, 1],
                      "prob": [0.1, 0.2, 0.3, 0.9, 0.2, 0.8]})
    ci = bt.bootstrap_scores(p, n_boot=200, seed=0)         # some resamples draw month 2024-01 twice: all zeros
    assert all(np.isfinite(v) for pair in ci.values() for v in pair)


def test_run_backtests_and_summary_table_end_to_end_on_synthetic_frame():
    from ahis.forecasting import run
    f = _frame(seed=7)
    groups = {"A": ["x2", "x3"], "A+": COLS}                 # A has only noise, A+ has the signal column
    cfgs = {"logreg": {"grid": {"C": [0.1, 1.0]}}}
    preds, chosen = run.run_backtests(f, groups, ["A", "A+"], ["logreg"], cfgs, "2022-01", "2022-12",
                                      "2023-01", "2024-12", embargo=6)
    assert set(preds["group"]) == {"A", "A+"} and len(chosen) == 2
    # every group is scored on exactly the same rows
    keys = {g: set(zip(d["region"], d["category"], d["month"])) for g, d in preds.groupby("group")}
    assert keys["A"] == keys["A+"]
    base = bt.baseline_predictions(f, "2023-01", "2024-12", embargo=6)
    table = run.summary_table(preds, base, n_boot=100)
    assert list(table["group"])[:2] == ["A", "A+"] and "persistence" in set(table["group"])
    a, aplus = table.set_index("group").loc["A"], table.set_index("group").loc["A+"]
    assert aplus["roc_auc"] > a["roc_auc"] and aplus["pr_auc_lo"] <= aplus["pr_auc"] <= aplus["pr_auc_hi"]
