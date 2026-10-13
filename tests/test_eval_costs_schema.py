import copy
import json

import pandas as pd
import pytest

from ahis import costs
from ahis.config import ROOT
from ahis.eval import metrics, splits
from ahis.schema import validate_record


# ---------------------------------------------------------------- metrics

def test_multilabel_prf_hand_computed():
    y_true = [{"a", "b"}, {"a"}, {"b"}]
    y_pred = [{"a"}, {"a", "b"}, {"b"}]
    r = metrics.multilabel_prf(y_true, y_pred)
    assert r["per_class"]["a"]["f1"] == pytest.approx(1.0)
    assert r["per_class"]["b"]["f1"] == pytest.approx(0.5)
    assert r["micro"]["f1"] == pytest.approx(0.75)
    assert r["macro"]["f1"] == pytest.approx(0.75)


def test_macro_supported_ignores_labels_never_in_gold():
    r = metrics.multilabel_prf([{"a"}], [{"a", "ghost"}], labels=["a", "ghost", "unused"])
    assert r["macro"]["f1"] < r["macro_supported"]["f1"] == pytest.approx(1.0)


def test_item_f1():
    assert metrics.item_f1(set(), set()) == 1.0
    assert metrics.item_f1({"a"}, set()) == 0.0
    assert metrics.item_f1({"a", "b"}, {"a"}) == pytest.approx(2 / 3)


def test_bootstrap_and_paired_diff():
    ci = metrics.bootstrap_ci([0.5] * 20)
    assert ci["lo"] == ci["hi"] == ci["mean"] == 0.5
    d = metrics.paired_bootstrap_diff([1, 1, 1, 1], [0, 0, 0, 0])
    assert d["mean_diff"] == 1 and d["lo"] == 1 and d["p_two_sided"] == 0
    same = metrics.paired_bootstrap_diff([1, 2, 3], [1, 2, 3])
    assert same["mean_diff"] == 0 and same["p_two_sided"] == 1.0


def test_pr_auc_and_brier():
    assert metrics.pr_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert metrics.brier([0, 1], [0.0, 1.0]) == 0.0


# ---------------------------------------------------------------- splits

def test_time_split_boundaries():
    df = pd.DataFrame({"month": ["2022-12", "2023-01", "2023-12", "2024-01"], "acn": list("abcd")})
    tr, va, te = splits.time_split(df, "month", "2022-12", "2023-12")
    assert list(tr.acn) == ["a"] and list(va.acn) == ["b", "c"] and list(te.acn) == ["d"]


def test_rolling_origin_with_embargo_never_leaks():
    months = [str(m) for m in pd.period_range("2020-01", "2021-12", freq="M")]
    wins = list(splits.rolling_origin(months, initial_train=12, horizon=1, embargo=1))
    assert len(wins) == 12
    for train, test in wins:
        splits.assert_time_ordered(train, test)
    train0, test0 = wins[0]
    assert len(train0) == 11 and test0 == ["2021-01"]      # last month before test is held out


def test_assert_disjoint_and_fewshot_from_train():
    a = pd.DataFrame({"acn": ["1", "2"]})
    b = pd.DataFrame({"acn": ["3"]})
    splits.assert_disjoint("acn", a, b)
    with pytest.raises(AssertionError):
        splits.assert_disjoint("acn", a, pd.DataFrame({"acn": ["2"]}))
    pool = splits.fewshot_pool(a, n=5, seed=1)
    assert set(pool.acn) <= set(a.acn)


# ---------------------------------------------------------------- costs

def test_estimate_cost_arithmetic():
    c = costs.estimate_cost(1000, 400, 300, passes=2, instruction_tokens=400, fewshot_tokens=0, retry_rate=0,
                            price_input_usd_per_mtok=1.0, price_output_usd_per_mtok=2.0, usd_inr=80)
    assert c["calls"] == 2000
    assert c["input_tokens"] == 2000 * 800 and c["output_tokens"] == 2000 * 300
    assert c["cost_usd"] == pytest.approx(1.6 + 1.2)
    assert c["cost_inr"] == pytest.approx(2.8 * 80)


def test_costs_require_prices_and_budget_check():
    with pytest.raises(ValueError):
        costs.estimate_cost(10, 400, 300, price_input_usd_per_mtok=None, price_output_usd_per_mtok=1, usd_inr=80)
    assert costs.within_budget(100, None) is None
    assert costs.within_budget(100, 200) is True and costs.within_budget(300, 200) is False
    assert costs.tokens_from_chars(4000) == 1000


# ---------------------------------------------------------------- schema

def example():
    return json.loads((ROOT / "schemas" / "example_record.json").read_text(encoding="utf-8"))


def test_example_record_is_valid():
    assert validate_record(example()) == []


def test_bad_records_are_caught():
    bad = example(); bad["factors"][0]["label"] = "Nonsense"
    assert any("not in taxonomy" in p for p in validate_record(bad))

    no_ev = example(); no_ev["factors"][0]["evidence"] = ""
    assert any("no evidence" in p for p in validate_record(no_ev))

    missing = example(); del missing["acn"]
    assert any("acn" in p for p in validate_record(missing))

    extra = copy.deepcopy(example()); extra["surprise"] = 1
    assert validate_record(extra)

    badmonth = example(); badmonth["month"] = "2023-13"
    assert validate_record(badmonth)
