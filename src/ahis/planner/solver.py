"""Hand-written solvers for the planning problem (D-35), as BFS, Dijkstra and A* are hand-written in ahis.graph.

The problem is stated as a CSP: one variable per series, whose values are that series' eligible candidate months (best score first) or "skip", so the
"at most one item per series" constraint holds by construction; the global limits (total K, per region m, per category n) are checked as items are chosen.
Items whose score is not positive are never chosen (they would only use a slot).

  greedy        best score first, skip an item that breaks a limit. A baseline: fast, not always optimal.
  backtracking  depth-first over the variables in a fixed order, checking the limits on each choice, no other pruning. Exact.
  optimized     backtracking plus forward checking (a variable whose limits are already used up is dropped without branching), most-constrained-variable
                first, best value first, and branch and bound: the partial score plus the best possible score of the free slots must beat the best plan
                found so far, which starts from the greedy plan. Exact.
  exhaustive    every subset of up to K items, for tests on small instances only.

`nodes` counts the values tried (an item or "skip" for one variable), the same unit for the two exact searches, so their work can be compared.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations

from .candidates import Item
from .model import Problem, check

EPS = 1e-12


@dataclass
class Result:
    solver: str
    plan: list[str]
    score: float
    nodes: int
    seconds: float
    optimal: bool | None = None          # True for an exact search that finished, None for greedy
    timed_out: bool = False
    violations: list[str] = field(default_factory=list)


@dataclass
class _Var:
    key: tuple[str, str]
    region: str
    category: str
    options: list[Item]                   # eligible, score > 0, best first (ties by item id)


def _compile(problem: Problem) -> list[_Var]:
    groups: dict[tuple[str, str], list[Item]] = {}
    for it in problem.eligible:
        if it.score > 0:
            groups.setdefault(it.series, []).append(it)
    return [_Var(k, k[0], k[1], sorted(v, key=lambda i: (-i.score, i.item_id))) for k, v in sorted(groups.items())]


def _result(name, problem, chosen, nodes, t0, optimal, timed_out=False) -> Result:
    plan = [i.item_id if isinstance(i, Item) else i for i in chosen]
    return Result(name, plan, problem.score(plan), nodes, time.perf_counter() - t0, optimal, timed_out, check(plan, problem))


def greedy(problem: Problem) -> Result:
    t0, lim = time.perf_counter(), problem.limits
    rc, cc, used, plan, nodes = Counter(), Counter(), set(), [], 0
    for it in sorted((i for i in problem.eligible if i.score > 0), key=lambda i: (-i.score, i.item_id)):
        nodes += 1
        if len(plan) < lim.k and rc[it.region] < lim.per_region and cc[it.category] < lim.per_category and it.series not in used:
            plan.append(it)
            rc[it.region] += 1
            cc[it.category] += 1
            used.add(it.series)
    return _result("greedy", problem, plan, nodes, t0, None)


def backtracking(problem: Problem, max_nodes: int | None = None) -> Result:
    t0, lim = time.perf_counter(), problem.limits
    vars_ = _compile(problem)
    best_score, best_plan, nodes, stop = 0.0, [], 0, False
    chosen, rc, cc = [], Counter(), Counter()

    def rec(i: int, score: float) -> None:
        nonlocal best_score, best_plan, nodes, stop
        if stop:
            return
        if i == len(vars_):
            if score > best_score + EPS:
                best_score, best_plan = score, list(chosen)
            return
        v = vars_[i]
        for opt in v.options + [None]:
            nodes += 1
            if max_nodes is not None and nodes > max_nodes:
                stop = True
                return
            if opt is None:
                rec(i + 1, score)
                continue
            if len(chosen) >= lim.k or rc[v.region] >= lim.per_region or cc[v.category] >= lim.per_category:
                continue
            chosen.append(opt)
            rc[v.region] += 1
            cc[v.category] += 1
            rec(i + 1, score + opt.score)
            chosen.pop()
            rc[v.region] -= 1
            cc[v.category] -= 1

    rec(0, 0.0)
    return _result("backtracking", problem, best_plan, nodes, t0, not stop, stop)


def optimized(problem: Problem, max_nodes: int | None = None, warm_start: bool = True) -> Result:
    t0, lim = time.perf_counter(), problem.limits
    vars_ = _compile(problem)
    g = greedy(problem) if warm_start else None
    best_score = g.score if g else 0.0
    best_plan = [problem.by_id[i] for i in g.plan] if g else []
    nodes, stop = 0, False
    chosen, rc, cc = [], Counter(), Counter()

    def free_options(v: _Var) -> list[Item]:
        # forward checking: once a limit is used up, the variable can only be skipped
        if len(chosen) >= lim.k or rc[v.region] >= lim.per_region or cc[v.category] >= lim.per_category:
            return []
        return v.options

    def rec(free: list[_Var], score: float) -> None:
        nonlocal best_score, best_plan, nodes, stop
        if stop:
            return
        if score > best_score + EPS:                          # skipping every free variable is itself a valid plan
            best_score, best_plan = score, list(chosen)
        doms = [(v, d) for v in free if (d := free_options(v))]
        if not doms:
            return
        slots = lim.k - len(chosen)
        bound = score + sum(sorted((d[0].score for _, d in doms), reverse=True)[:slots])
        if bound <= best_score + EPS:                         # even the best case cannot beat the best plan so far
            return
        v, d = min(doms, key=lambda x: (len(x[1]), -x[1][0].score, x[0].key))      # most constrained variable first
        rest = [w for w, _ in doms if w is not v]
        for opt in d:
            nodes += 1
            if max_nodes is not None and nodes > max_nodes:
                stop = True
                return
            chosen.append(opt)
            rc[v.region] += 1
            cc[v.category] += 1
            rec(rest, score + opt.score)
            chosen.pop()
            rc[v.region] -= 1
            cc[v.category] -= 1
        nodes += 1                                            # the skip value
        rec(rest, score)

    rec(vars_, 0.0)
    return _result("optimized", problem, best_plan, nodes, t0, not stop, stop)


def exhaustive(problem: Problem, max_items: int = 22) -> Result:
    """Every subset of up to K positive-score eligible items that passes `check`. For tests on small instances; refuses large ones."""
    t0 = time.perf_counter()
    items = [i for i in problem.eligible if i.score > 0]
    if len(items) > max_items:
        raise ValueError(f"{len(items)} candidates: exhaustive search is for small instances (at most {max_items})")
    best_score, best, nodes = 0.0, [], 0
    for r in range(0, problem.limits.k + 1):
        for combo in combinations(items, r):
            nodes += 1
            ids = [i.item_id for i in combo]
            if not check(ids, problem):
                s = problem.score(ids)
                if s > best_score + EPS:
                    best_score, best = s, ids
    return _result("exhaustive", problem, best, nodes, t0, True)


SOLVERS = {"greedy": greedy, "backtracking": backtracking, "optimized": optimized}
