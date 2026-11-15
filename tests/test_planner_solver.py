"""Tests for the planner's problem, check() and the hand-written solvers (D-35). SYNTHETIC instances only: they test the code, never report a result."""

import random

import pytest

from ahis.planner import solver as sv
from ahis.planner.candidates import Item
from ahis.planner.model import Limits, Problem, check


def mk(region, cat, month, score, n=5, ok=True):
    return Item(item_id=f"{region}|{cat}|{month}", region=region, category=cat, month=month, n_reports=n, baseline_mean=4.0 if ok else None,
                baseline_sd=1.0 if ok else None, excess_sd=score, elevated=score > 1, baseline_ok=ok, acns=[f"9{i}" for i in range(n)], score=score)


def problem(items, k=3, m=2, n=2, s=3):
    return Problem(items, Limits(k, m, n, s))


# ---- a hand-made problem with a known best plan ------------------------------------------------------------------------------

ITEMS = [mk("E", "a", "m1", 0.9), mk("E", "a", "m2", 0.8), mk("E", "b", "m1", 0.7), mk("E", "c", "m1", 0.6),
         mk("W", "a", "m1", 0.5), mk("W", "b", "m1", 0.4), mk("N", "c", "m1", 0.3)]


def test_the_known_best_plan_respects_every_limit():
    p = problem(ITEMS, k=3, m=2, n=2)
    # E|a (0.9, the better of E|a's two months), E|b (0.7): region E is then full (m = 2); next best W|a 0.5 (category a has only one so far)
    for solve in (sv.backtracking, sv.optimized, sv.exhaustive):
        r = solve(p)
        assert r.score == pytest.approx(0.9 + 0.7 + 0.5) and not r.violations
        assert set(r.plan) == {"E|a|m1", "E|b|m1", "W|a|m1"}


def test_one_item_per_series_the_better_month_wins():
    r = sv.optimized(problem([mk("E", "a", "m1", 0.5), mk("E", "a", "m2", 0.9)], k=3, m=3, n=3))
    assert r.plan == ["E|a|m2"] and r.score == pytest.approx(0.9)


def test_greedy_can_be_beaten_and_is_never_better_than_the_optimum():
    # greedy takes the 0.6 item first and then cannot take both 0.5 items (category limit n = 1 makes the two 0.5 items share nothing but the slot count)
    items = [mk("E", "a", "m1", 0.6), mk("E", "b", "m1", 0.5), mk("W", "a", "m1", 0.5)]
    p = problem(items, k=2, m=1, n=1)
    g, opt = sv.greedy(p), sv.optimized(p)
    assert g.score == pytest.approx(0.6 + 0.0) or g.score <= opt.score + 1e-9
    assert opt.score == pytest.approx(1.0) and set(opt.plan) == {"E|b|m1", "W|a|m1"} and g.score < opt.score        # 0.5 + 0.5 beats 0.6 alone
    assert not g.violations and not opt.violations


# ---- the limits ----------------------------------------------------------------------------------------------------------------

def test_total_region_and_category_limits_are_enforced():
    items = [mk("E", c, "m1", 0.9 - 0.1 * i) for i, c in enumerate("abcd")] + [mk(r, "a", "m1", 0.3) for r in "WNS"]
    for solve in (sv.greedy, sv.backtracking, sv.optimized):
        r = solve(problem(items, k=3, m=2, n=2))
        assert len(r.plan) <= 3 and not r.violations
        assert sum(i.startswith("E|") for i in r.plan) <= 2
        assert sum("|a|" in i for i in r.plan) <= 2


def test_ineligible_items_are_never_chosen():
    items = [mk("E", "a", "m1", 0.9, n=2), mk("E", "b", "m1", 0.8, ok=False), mk("W", "a", "m1", 0.1), mk("W", "b", "m1", 0.0), mk("N", "a", "m1", -1.0)]
    p = problem(items, k=5, m=5, n=5, s=3)
    assert [i.item_id for i in p.eligible] == ["W|a|m1", "W|b|m1", "N|a|m1"]
    for solve in (sv.greedy, sv.backtracking, sv.optimized):
        r = solve(p)
        assert r.plan == ["W|a|m1"] and not r.violations                       # fewer than s reports, an undefined baseline, and a score of 0 or below are skipped


def test_an_impossible_problem_gives_an_empty_plan_not_a_bad_one():
    p = problem([mk("E", "a", "m1", 0.9, n=1)], s=3)
    for solve in (sv.greedy, sv.backtracking, sv.optimized, sv.exhaustive):
        r = solve(p)
        assert r.plan == [] and r.score == 0.0 and not r.violations
    assert sv.optimized(problem([], k=3)).plan == []


# ---- check() -------------------------------------------------------------------------------------------------------------------

def test_check_lists_every_violated_constraint_in_words():
    p = problem(ITEMS + [mk("E", "d", "m1", 0.2, n=1), mk("X", "z", "m1", 0.1, ok=False)], k=3, m=2, n=2, s=3)
    bad = check(["E|a|m1", "E|a|m2", "W|a|m1", "E|b|m1", "E|c|m1", "E|d|m1", "X|z|m1", "E|a|m1"], p)
    text = " | ".join(bad)
    for needle in ("chosen more than once", "at most 3 allowed", "items in region E", "items in category a", "from the series E / a",
                   "only 1 supporting reports", "no defined baseline"):
        assert needle in text, needle
    assert check(["nope|a|m1"], p) == ["unknown items: ['nope|a|m1']"]
    assert check(["E|a|m1", "E|b|m1", "W|a|m1"], p) == []
    assert check([], p) == []


def test_duplicate_candidate_ids_are_rejected():
    with pytest.raises(ValueError):
        Problem([mk("E", "a", "m1", 0.5), mk("E", "a", "m1", 0.6)], Limits(2, 1, 1, 1))


# ---- the exact searches against exhaustive search on random instances --------------------------------------------------------

def _random_problem(seed):
    rng = random.Random(seed)
    items = []
    for r in "ABC":
        for c in "xyz":
            for m in ("m1", "m2"):
                if rng.random() < 0.75:
                    items.append(mk(r, c, m, round(rng.random(), 3), n=rng.randint(1, 8), ok=rng.random() < 0.9))
    return problem(items, k=rng.randint(1, 5), m=rng.randint(1, 3), n=rng.randint(1, 3), s=rng.randint(1, 4))


def _tight_problem(seed):
    """Instances built so that greedy is often NOT optimal (tight region and category limits, scores close together): they make a search with a
    wrong bound or a missing limit fail, which the easy random instances above do not always do."""
    rng = random.Random(1000 + seed)
    items = [mk(r, c, m, round(0.4 + 0.3 * rng.random(), 3)) for r in "ABCD" for c in "xyz" for m in ("m1", "m2") if rng.random() < 0.8]
    return problem(items, k=rng.randint(3, 5), m=1, n=rng.randint(1, 2), s=1)


@pytest.mark.parametrize("seed", range(40))
def test_the_exact_solvers_match_exhaustive_search_and_every_plan_is_valid(seed):
    p = _random_problem(seed)
    ref = sv.exhaustive(p)
    bt, op, gr = sv.backtracking(p), sv.optimized(p), sv.greedy(p)
    assert bt.score == pytest.approx(ref.score) and op.score == pytest.approx(ref.score)
    assert not bt.violations and not op.violations and not gr.violations and not ref.violations
    assert gr.score <= ref.score + 1e-9
    assert bt.optimal is True and op.optimal is True and gr.optimal is None


@pytest.mark.parametrize("seed", range(60))
def test_the_exact_solvers_match_exhaustive_search_on_tight_instances_with_and_without_the_greedy_start(seed):
    p = _tight_problem(seed)
    ref = sv.exhaustive(p, max_items=24)
    for r in (sv.backtracking(p), sv.optimized(p), sv.optimized(p, warm_start=False)):
        assert r.score == pytest.approx(ref.score) and not r.violations


def test_the_tight_instances_really_do_beat_greedy_often_enough_to_be_a_useful_test():
    beaten = sum(sv.greedy(p).score < sv.exhaustive(p, max_items=24).score - 1e-9 for p in map(_tight_problem, range(60)))
    assert beaten >= 8


@pytest.mark.parametrize("seed", range(10))
def test_the_optimized_search_never_does_more_work_than_plain_backtracking_and_does_not_need_the_greedy_start(seed):
    p = _random_problem(seed)
    bt, op, cold = sv.backtracking(p), sv.optimized(p), sv.optimized(p, warm_start=False)
    assert op.nodes <= bt.nodes
    assert cold.score == pytest.approx(bt.score)


def test_a_node_limit_stops_the_search_and_says_so():
    p = _random_problem(3)
    r = sv.backtracking(p, max_nodes=5)
    assert r.timed_out is True and r.optimal is False and r.nodes >= 5
    hard = problem([mk("E", "a", "m1", 0.6), mk("E", "b", "m1", 0.5), mk("W", "a", "m1", 0.5)], k=2, m=1, n=1)      # greedy is not optimal here, so the search must run
    o = sv.optimized(hard, max_nodes=1)
    assert o.timed_out is True and o.optimal is False and not o.violations                                           # whatever it returns is still a valid plan
    assert sv.optimized(p, max_nodes=1).optimal is True                                                              # a greedy plan that is already optimal needs no search


def test_exhaustive_search_refuses_large_instances():
    big = problem([mk(f"R{i}", "a", "m1", 0.5) for i in range(30)], k=3, m=1, n=30)
    with pytest.raises(ValueError, match="small instances"):
        sv.exhaustive(big)
