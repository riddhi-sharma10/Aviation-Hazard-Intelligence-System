import numpy as np
import pandas as pd
import pytest

from ahis.forecasting import compare as cp

MONTHS = [str(m) for m in pd.period_range("2024-01", "2025-12", freq="M")]


def _preds(seed=0, n_series=4):
    """Synthetic test predictions (code testing only): a null score, a good score and a noisy copy of the good one."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_series):
        for m in MONTHS:
            y = int(rng.random() < 0.25)
            good = np.clip(0.2 + 0.5 * y + rng.normal(0, 0.15), 0.01, 0.99)
            rows.append({"region": f"R{s}", "category": "c", "month": m, "target": y, "good": good,
                         "null": 0.25, "good2": np.clip(good + rng.normal(0, 0.001), 0.01, 0.99)})
    return pd.DataFrame(rows)


def _model(df, col):
    return df[["region", "category", "month", "target"]].assign(prob=df[col])


def test_identical_models_give_zero_difference_and_cover_zero():
    d = _preds()
    r = cp.paired_month_bootstrap(_model(d, "good"), _model(d, "good"), "brier", n_boot=200)
    assert r["diff"] == 0 and r["lo"] == 0 == r["hi"] and r["p_two_sided"] == 1.0
    assert cp.verdict(r, "brier") == "no detectable difference"


def test_a_model_with_real_signal_beats_the_null_on_brier_and_pr_auc():
    d = _preds()
    brier = cp.paired_month_bootstrap(_model(d, "good"), _model(d, "null"), "brier", n_boot=300)
    assert brier["diff"] < 0 and brier["hi"] < 0                       # lower Brier = better
    assert cp.verdict(brier, "brier") == "first model better"
    pr = cp.paired_month_bootstrap(_model(d, "good"), _model(d, "null"), "pr_auc", n_boot=300)
    assert pr["diff"] > 0 and pr["lo"] > 0
    assert cp.verdict(pr, "pr_auc") == "first model better"
    flipped = cp.paired_month_bootstrap(_model(d, "null"), _model(d, "good"), "brier", n_boot=300)
    assert flipped["diff"] > 0 and cp.verdict(flipped, "brier") == "second model better"


def test_two_near_identical_models_are_not_called_different():
    d = _preds()
    r = cp.paired_month_bootstrap(_model(d, "good"), _model(d, "good2"), "brier", n_boot=300)
    assert abs(r["diff"]) < 1e-3 and r["lo"] <= 0 <= r["hi"]


def test_row_order_does_not_change_the_result():
    d = _preds(seed=3)
    a, b = _model(d, "good"), _model(d, "null")
    r1 = cp.paired_month_bootstrap(a, b, "brier", n_boot=200, seed=5)
    r2 = cp.paired_month_bootstrap(a.sample(frac=1, random_state=1), b, "brier", n_boot=200, seed=5)
    assert r1 == pytest.approx(r2, abs=1e-12)          # summation order may differ in the last digit


def test_same_seed_same_interval_and_both_models_get_the_same_months(monkeypatch):
    d = _preds(seed=4)
    a, b = _model(d, "good"), _model(d, "null")
    assert cp.paired_month_bootstrap(a, b, n_boot=100, seed=1) == cp.paired_month_bootstrap(a, b, n_boot=100, seed=1)
    # b is a copy of a with one probability changed in one month: the paired difference must respond only to that
    c = a.copy()
    c.loc[c["month"] == "2024-03", "prob"] = 0.5
    r = cp.paired_month_bootstrap(a, c, "brier", n_boot=200)
    assert r["diff"] != 0 and r["n_months"] == 24


def test_unaligned_rows_or_labels_are_rejected():
    d = _preds()
    a, b = _model(d, "good"), _model(d, "null")
    with pytest.raises(ValueError):
        cp.align(a, b.iloc[:-1])
    flipped = b.copy()
    flipped.loc[flipped.index[0], "target"] = 1 - flipped.loc[flipped.index[0], "target"]
    with pytest.raises(ValueError):
        cp.align(a, flipped)


def test_compare_table_has_every_pair_model_and_metric():
    d = _preds()
    preds = pd.concat([_model(d, "good").assign(model=m, group=g) for m in ("logreg", "hgb")
                       for g in ("A", "A+", "B")], ignore_index=True)
    t = cp.compare_table(preds, [("B", "A+", "headline"), ("A+", "A", "context")], ["logreg", "hgb"],
                         ["brier", "pr_auc"], n_boot=50)
    assert len(t) == 2 * 2 * 2 and set(t["comparison"]) == {"B vs A+", "A+ vs A"}
    assert (t["diff"] == 0).all() and (t["reading"] == "no detectable difference").all()
