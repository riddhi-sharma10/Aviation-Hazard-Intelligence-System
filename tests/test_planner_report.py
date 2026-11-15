"""Tests for the plan description and the evaluation helpers of the planner (D-35). SYNTHETIC data only."""

import copy

import numpy as np
import pandas as pd
import pytest

from ahis.planner import evaluate as ev
from ahis.planner import report as rp
from ahis.planner import solver as sv
from ahis.planner.candidates import Item
from ahis.planner.model import Limits, Problem
from test_planner_candidates import CFG, MONTHS, _reports_from, _wide


def _item(region, cat, month, score, n=8, theme=("human_factor:Fatigue", 0.4), acns=12, path=None):
    return Item(item_id=f"{region}|{cat}|{month}", region=region, category=cat, month=month, n_reports=n, baseline_mean=4.0, baseline_sd=1.5, excess_sd=2.5,
                elevated=True, baseline_ok=True, acns=[f"9{i:05d}" for i in range(acns)], theme_label=theme[0], theme_share=theme[1], score=score,
                components={"excess": 0.83, "theme": 0.4, "graph": 0.0}, graph_path=path)


def _problem():
    items = [_item("E", "a", "2025-01", 1.1), _item("W", "b", "2025-02", 0.9, path=["Fatigue", "Mid", "a"]), _item("E", "b", "2025-01", 0.7),
             _item("N", "a", "2025-03", 0.5), _item("S", "c", "2025-03", 0.1, n=1)]
    return Problem(items, Limits(2, 1, 2, 3))


def test_the_description_shows_each_item_its_score_parts_its_evidence_and_the_standing_note():
    p = _problem()
    r = sv.optimized(p)
    text = rp.describe_plan(p, r, "2025-09", max_acns=3)
    assert "Plan for 2025-09" in text and "candidate months 2025-01 to 2025-03" in text and "solver: optimized" in text
    assert "E / a, 2025-01: score 1.10 (excess 0.83, theme 0.40, graph 0.00)" in text
    assert "so the month is 2.5 SD above it and elevated (D-4 rule)" in text
    assert "theme: the share of reports labelled human_factor:Fatigue is 40 points above" in text
    assert "supporting reports (ACN): 900000, 900001, 900002 and 9 more" in text
    assert "graph path (association): Fatigue -> Mid -> a" in text and "comes from the analysts' codes" in text
    assert "Constraint check: passed" in text and rp.NOTE in text
    assert "not a measure of risk" in text and "not proof of causation" in text and "not validated" in text


def test_the_description_says_so_when_there_is_no_plan_and_lists_the_next_best_items():
    none = Problem([_item("S", "c", "2025-03", 0.4, n=1)], Limits(2, 1, 1, 3))
    text = rp.describe_plan(none, sv.optimized(none), "2025-09")
    assert text.startswith("Plan for 2025-09") and "No plan" in text and rp.NOTE in text
    p = _problem()
    text = rp.describe_plan(p, sv.optimized(p), "2025-09")
    assert "Next best eligible items that were not chosen" in text and "N / a 2025-03" in text


def test_a_failed_constraint_check_is_printed_not_hidden():
    p = _problem()
    r = sv.Result("bad", ["E|a|2025-01", "E|b|2025-01"], 1.8, 0, 0.0, None, False, ["2 items in region E, at most 1 allowed"])
    assert "FAILED: 2 items in region E" in rp.describe_plan(p, r, "2025-09")


# ---- evaluation helpers ----------------------------------------------------------------------------------------------------------

def _world():
    wide = _wide()
    wide[("E", "a")] = 5.0 + np.arange(len(MONTHS)) % 4                                   # some variation so the baseline has a spread
    reports = _reports_from(wide)
    idx = reports.groupby(["region", "category", "month"])["acn"].apply(list).to_dict()
    target = {("E", "a", str(m)): int(i % 5 == 0) for i, m in enumerate(MONTHS)}
    return ev.World(wide, reports, [("E", "a"), ("E", "b")], None, idx, target)


def _cfg():
    c = copy.deepcopy(CFG)
    c["splits"] = {"val_end": "2019-12"}
    return c


def test_overrides_change_a_copy_not_the_config():
    cfg = _cfg()
    c2 = ev.with_overrides(cfg, max_items=3, weights={"theme_share": 0.0})
    assert c2["planner"]["max_items"] == 3 and c2["planner"]["weights"]["theme_share"] == 0.0 and c2["planner"]["weights"]["excess_sd"] == 1.0
    assert cfg["planner"]["max_items"] == 5 and cfg["planner"]["weights"]["theme_share"] == 0.5


def test_planning_months_are_the_forecast_test_period():
    assert ev.planning_months(_cfg())[0] == "2020-01" and ev.planning_months(_cfg())[-1] == "2020-12"


def test_the_solver_comparison_runs_all_three_and_every_plan_is_valid():
    rows = ev.compare_solvers(_world(), ["2020-06", "2020-07"], _cfg())
    assert [r["solver"] for r in rows] == ["greedy", "backtracking", "optimized", "optimized_cold"] * 2 and all(r["violations"] == 0 for r in rows)
    s = ev.summarize_solvers(rows, n_boot=50)
    best = {m: max(r["score"] for r in rows if r["month"] == m) for m in ("2020-06", "2020-07")}
    assert s["months"] == 2 and s["by_solver"]["optimized"]["optimal_months"] == 2
    assert s["by_solver"]["backtracking"]["mean_score"] == pytest.approx(s["by_solver"]["optimized"]["mean_score"]) == pytest.approx(np.mean(list(best.values())))
    assert s["by_solver"]["greedy"]["mean_gap"] >= 0 and s["by_solver"]["optimized"]["mean_nodes"] <= s["by_solver"]["backtracking"]["mean_nodes"]


def test_stability_is_a_share_between_zero_and_one_and_unchanged_settings_keep_everything():
    rows = ev.stability(_world(), ["2020-06", "2020-07", "2020-08"], _cfg(), n_boot=50)
    assert rows and all(0.0 <= r["items_kept"] <= 1.0 and 0.0 <= r["series_kept"] <= 1.0 for r in rows)
    same = ev.with_overrides(_cfg(), max_items=5)                                          # the baseline value: nothing moves
    w = _world()
    assert ev._plan(w, "2020-06", same) == ev._plan(w, "2020-06", _cfg())


def test_the_hindsight_check_counts_elevated_series_in_the_month_after_the_window():
    h = ev.hindsight(_world(), ["2020-06", "2020-07"], _cfg())
    assert h["chosen_n"] <= h["all_n"] and 0 <= h["chosen_elevated"] <= h["chosen_n"] and h["all_n"] == 2          # only the series with a defined target count
    assert h["all_rate"] == pytest.approx(h["all_elevated"] / h["all_n"])


def test_the_generated_tables_state_that_there_is_no_ground_truth():
    w = _world()
    rows = ev.compare_solvers(w, ["2020-06", "2020-07"], _cfg())
    s = ev.summarize_solvers(rows, n_boot=50)
    st = ev.stability(w, ["2020-06", "2020-07"], _cfg(), n_boot=50)
    h = ev.hindsight(w, ["2020-06", "2020-07"], _cfg())
    md = ev.to_markdown(_cfg(), s, st, h, rows, [{"setting": "baseline", "summary": s}])
    assert "no ground truth" in md and "nothing here is an accuracy" in md and "Hindsight sanity check (not evidence of value)" in md
    assert "The same comparison under other limits" in md and "| greedy |" in md and "| optimized |" in md and "| optimized_cold |" in md
