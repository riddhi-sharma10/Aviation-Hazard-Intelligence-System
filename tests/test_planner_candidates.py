"""Tests for the planner's candidates and score (D-35). SYNTHETIC data (ACNs start with 9) only tests the code, never reports a result."""

import copy

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from ahis.data import airports
from ahis.forecasting import dataset as ds
from ahis.planner import candidates as cd
from ahis.planner import scoring as sc

CFG = {
    "data": {"date_range": {"start": "2018-01", "end": "2020-12"}},
    "forecasting": {"categories": ["a", "b"], "target": {"window_months": 12, "k_sd": 1.0, "min_trailing_mean": 1.0}, "asrs_filing_lag_months": 6},
    "splits": {"val_end": "2019-12"},
    "sparsity": {"min_mean_reports_per_month": 2.0, "min_defined_months": 24, "min_viable_series": 1, "min_viable_airports": 1, "min_pooled_test_positives": 1},
    "predictor": {"exclude_regions": ["Gone"]},
    "planner": {"window_months": 3, "max_items": 5, "max_per_region": 2, "max_per_category": 2, "min_reports": 3, "baseline_months": 12,
                "cap_excess_sd": 3.0, "weights": {"excess_sd": 1.0, "theme_share": 0.5, "graph_path": 0.0}},
}
MONTHS = pd.period_range("2018-01", "2020-12", freq="M")


def _wide(jump_from="2019-10"):
    cols = pd.MultiIndex.from_tuples([("E", "a"), ("W", "a"), ("E", "b")], names=["airport", "category"])
    w = pd.DataFrame(5.0, index=MONTHS, columns=cols)
    w.loc[MONTHS >= pd.Period(jump_from, "M"), ("E", "a")] = 15.0
    w[("W", "a")] = 0.3                                   # a very thin series: its baseline mean is below the minimum
    return w


def _reports_from(wide):
    rows, k = [], 0
    for (region, cat) in wide.columns:
        for m in wide.index:
            for _ in range(int(wide.loc[m, (region, cat)])):
                k += 1
                rows.append({"acn": f"9{k:06d}", "region": region, "category": cat, "month": str(m)})
    return pd.DataFrame(rows)


# ---- the report table and the counts ---------------------------------------------------------------------------------------------

def _df():
    ord_region = airports.faa_region("ORD")
    rows = [
        (1, "2019-03", "ORD", True, ["a", "b"]),        # resolved: one row per category
        (2, "2019-03", "ORD", False, ["a"]),            # unresolved airport: left out
        (3, "2017-12", "ORD", True, ["a"]),             # before the date range
        (4, "2019-04", "ORD", True, ["z"]),             # a category the forecast does not use
        (5, "2019-04", "ORD", True, []),                # no hazard category at all
    ]
    df = pd.DataFrame(rows, columns=["acn", "month", "airport", "airport_resolved", "hazard_categories"])
    return df, ord_region


def test_the_report_table_keeps_resolved_in_range_reports_of_the_forecast_categories_with_string_acns():
    df, region = _df()
    r = cd.report_table(df, CFG)
    assert sorted(zip(r["acn"], r["category"])) == [("1", "a"), ("1", "b")] and set(r["region"]) == {region} and set(r["month"]) == {"2019-03"}
    assert all(isinstance(a, str) for a in r["acn"])


def test_the_counts_from_reports_equal_the_forecast_counts():
    df, region = _df()
    wide = cd.counts_from_reports(cd.report_table(df, CFG), CFG)
    ref = ds.build_counts(df, CFG)
    assert list(wide.index) == list(ref.index)
    for col in ref.columns:
        got = wide[col] if col in wide.columns else pd.Series(0.0, index=wide.index)
        assert np.allclose(got.to_numpy(), ref[col].to_numpy()), col


def test_the_window_is_the_latest_complete_months():
    assert cd.window_months("2025-10", 3, 6) == ["2025-01", "2025-02", "2025-03"]          # t-7 is the last complete month
    assert cd.window_months("2020-06", 1, 6) == ["2019-11"]


def test_viable_series_uses_the_sparsity_thresholds_and_leaves_out_the_dropped_regions():
    cols = pd.MultiIndex.from_tuples([("E", "a"), ("Gone", "a"), ("W", "b")], names=["airport", "category"])
    w = pd.DataFrame(5.0, index=MONTHS, columns=cols)
    w[("W", "b")] = 0.1                                   # too sparse
    assert cd.viable_series(w, CFG) == [("E", "a")]


# ---- building the candidates -------------------------------------------------------------------------------------------------------

def test_candidates_carry_counts_baseline_excess_elevated_flag_and_the_cap():
    wide = _wide()
    items = cd.build_candidates("2020-06", wide, _reports_from(wide), [("E", "a")], CFG)      # window: 2019-09, 2019-10, 2019-11
    by = {i.month: i for i in items}
    assert list(by) == ["2019-09", "2019-10", "2019-11"] and all(i.series == ("E", "a") for i in items)
    assert by["2019-09"].n_reports == 5 and by["2019-09"].excess_sd == 0.0 and not by["2019-09"].elevated
    assert by["2019-10"].n_reports == 15 and by["2019-10"].elevated and by["2019-10"].excess_sd == CFG["planner"]["cap_excess_sd"]   # constant baseline: sd 0
    assert by["2019-11"].baseline_mean == pytest.approx((11 * 5 + 15) / 12) and by["2019-11"].excess_sd > 3 and by["2019-11"].elevated
    assert len(by["2019-10"].acns) == 15 and all(a.startswith("9") for a in by["2019-10"].acns)


def test_a_thin_series_or_too_little_history_has_no_baseline():
    wide = _wide()
    thin = cd.build_candidates("2020-06", wide, _reports_from(wide), [("W", "a")], CFG)
    assert all(not i.baseline_ok and i.excess_sd == 0.0 and not i.elevated for i in thin)          # trailing mean 0.3 is below the minimum of 1
    early = cd.build_candidates("2018-10", wide, _reports_from(wide), [("E", "b")], CFG)           # window 2018-02..2018-04: under 12 months of history
    assert early and all(i.baseline_mean is None and not i.baseline_ok for i in early)


def test_candidates_use_only_past_data_and_ignore_everything_after_the_window():
    wide = _wide()
    reports = _reports_from(wide)
    a = cd.build_candidates("2020-06", wide, reports, [("E", "a")], CFG)
    later = wide.copy()
    later.loc[later.index > pd.Period("2019-11", "M")] = 999.0                    # change only months after the last complete month
    b = cd.build_candidates("2020-06", later, reports[reports["month"] <= "2019-11"], [("E", "a")], CFG)
    for x, y in zip(a, b):
        assert (x.n_reports, x.excess_sd, x.baseline_mean, x.baseline_sd, x.elevated, x.acns) == (y.n_reports, y.excess_sd, y.baseline_mean, y.baseline_sd, y.elevated, y.acns)


def test_the_baseline_of_a_month_does_not_depend_on_that_month_itself():
    wide = _wide()
    a = {i.month: i for i in cd.build_candidates("2020-06", wide, _reports_from(wide), [("E", "a")], CFG)}
    own = wide.copy()
    own.loc[pd.Period("2019-11", "M"), ("E", "a")] = 99.0                                   # change the candidate month's own count
    b = {i.month: i for i in cd.build_candidates("2020-06", own, _reports_from(own), [("E", "a")], CFG)}
    assert b["2019-11"].n_reports == 99 and a["2019-11"].n_reports == 15                  # the count moved ...
    assert (b["2019-11"].baseline_mean, b["2019-11"].baseline_sd) == (a["2019-11"].baseline_mean, a["2019-11"].baseline_sd)   # ... the baseline did not
    assert b["2019-11"].excess_sd > a["2019-11"].excess_sd


def test_a_series_that_is_not_in_the_counts_is_skipped():
    wide = _wide()
    assert cd.build_candidates("2020-06", wide, _reports_from(wide), [("Nowhere", "a")], CFG) == []


# ---- the theme share ---------------------------------------------------------------------------------------------------------------

def test_the_theme_is_the_label_whose_share_rose_most_against_the_earlier_months():
    item = [f"i{k}" for k in range(4)]
    base = [f"b{k}" for k in range(10)]
    labels = {**{a: frozenset({"human_factor:Fatigue"}) for a in item[:3]}, **{"i3": frozenset({"contributing_factor:Weather"})},
              "b0": frozenset({"human_factor:Fatigue"}), **{a: frozenset({"contributing_factor:Weather"}) for a in base[1:6]}}
    label, rise = cd._theme(item, base, labels)
    assert label == "human_factor:Fatigue" and rise == pytest.approx(3 / 4 - 1 / 10)            # Weather: 0.25 - 0.5 is negative, so it is not the theme
    assert cd._theme(item, [], labels) == (None, 0.0) and cd._theme([], base, labels) == (None, 0.0)
    assert cd._theme(item, base, {}) == (None, 0.0)


def test_label_sets_keep_only_predicted_labels_on_the_theme_axes():
    long = pd.DataFrame({"acn": [1, 1, 1, 2], "axis": ["human_factor", "anomaly", "contributing_factor", "human_factor"],
                         "label": ["Fatigue", "Conflict", "Weather", "Workload"], "predicted": [1, 1, 0, 1]})
    assert cd.label_sets(long) == {"1": frozenset({"human_factor:Fatigue"}), "2": frozenset({"human_factor:Workload"})}   # anomaly is circular, predicted 0 is dropped


def test_candidates_get_a_theme_when_labels_are_given():
    wide = _wide()
    reports = _reports_from(wide)
    in_month = reports[(reports["category"] == "a") & (reports["region"] == "E") & (reports["month"] == "2019-10")]["acn"].tolist()
    labels = {a: frozenset({"human_factor:Fatigue"}) for a in in_month}                     # every report of that month carries the label, none earlier does
    items = cd.build_candidates("2020-06", wide, reports, [("E", "a")], CFG, labels=labels)
    jump = next(i for i in items if i.month == "2019-10")
    assert jump.theme_label == "human_factor:Fatigue" and jump.theme_share == pytest.approx(1.0)
    assert all(i.theme_label is None or i.month != "2019-09" for i in items)


# ---- the score ---------------------------------------------------------------------------------------------------------------------

def _item(**kw):
    base = dict(item_id="E|a|m", region="E", category="a", month="m", n_reports=5, baseline_mean=4.0, baseline_sd=1.0, excess_sd=1.5, elevated=True,
                baseline_ok=True, theme_label="human_factor:Fatigue", theme_share=0.4)
    base.update(kw)
    return cd.Item(**base)


def test_the_score_is_a_transparent_weighted_sum_that_grows_with_each_part():
    cfg = copy.deepcopy(CFG)
    w, cap = cfg["planner"]["weights"], cfg["planner"]["cap_excess_sd"]
    it = _item()
    sc.score_items([it], cfg)
    assert it.components == {"excess": pytest.approx(0.5), "theme": 0.4, "graph": 0.0}
    assert it.score == pytest.approx(w["excess_sd"] * 0.5 + w["theme_share"] * 0.4)
    lo, hi = _item(excess_sd=1.0), _item(excess_sd=2.0)
    assert sc.score_item(hi, w, cap) > sc.score_item(lo, w, cap)                             # monotone in the excess
    assert sc.score_item(_item(theme_share=0.8), w, cap) > sc.score_item(_item(theme_share=0.1), w, cap)       # and in the theme share


def test_the_excess_is_capped_and_a_negative_excess_scores_zero():
    cap = CFG["planner"]["cap_excess_sd"]
    w = CFG["planner"]["weights"]
    assert sc.score_item(_item(excess_sd=50.0, theme_share=0.0), w, cap) == pytest.approx(1.0)       # capped at the cap
    assert sc.score_item(_item(excess_sd=-2.0, theme_share=0.0), w, cap) == 0.0


def test_an_item_without_a_baseline_scores_zero_and_weights_come_from_the_config():
    cfg = copy.deepcopy(CFG)
    bad = _item(baseline_ok=False, excess_sd=3.0, theme_share=0.9)
    sc.score_items([bad], cfg)
    assert bad.score == 0.0
    cfg["planner"]["weights"] = {"excess_sd": 0.0, "theme_share": 2.0, "graph_path": 0.0}
    ok = _item()
    sc.score_items([ok], cfg)
    assert ok.score == pytest.approx(0.8)


def _graph():
    G = nx.DiGraph()
    for n, axis, lab in [("human_factor:Fatigue", "human_factor", "Fatigue"), ("anomaly:Mid", "anomaly", "Mid"), ("hazard:a", "hazard", "a"),
                         ("anomaly:Lonely", "anomaly", "Lonely")]:
        G.add_node(n, axis=axis, label=lab)
    for u, v, p in [("human_factor:Fatigue", "anomaly:Mid", 0.5), ("anomaly:Mid", "hazard:a", 0.3)]:
        G.add_edge(u, v, cost=-float(np.log(p)), confidence=p, cond_prob=p, n_acns=30, acns=[9001, 9002])
    return G


def test_the_graph_term_is_off_by_default_and_uses_the_weakest_edge_when_on():
    cfg = copy.deepcopy(CFG)
    it = _item()
    sc.score_items([it], cfg, graph=_graph())
    assert it.graph_strength == 0.0 and it.graph_path is None                                # weight 0: the graph is not even consulted
    cfg["planner"]["weights"]["graph_path"] = 1.0
    on = _item()
    sc.score_items([on], cfg, graph=_graph())
    assert on.graph_strength == pytest.approx(0.3) and on.graph_path == ["Fatigue", "Mid", "a"]
    assert on.score == pytest.approx(0.5 + 0.5 * 0.4 + 1.0 * 0.3)
    none = _item(theme_label="anomaly:Lonely")
    sc.score_items([none], cfg, graph=_graph())
    assert none.graph_strength == 0.0 and none.graph_path is None                            # no path: no strength, never a guessed one
