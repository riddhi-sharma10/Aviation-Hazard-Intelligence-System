"""Data for the Planner page (spec page 8): run the Phase 6 constraint planner with adjustable limits and show every item with its evidence.

Illustrative only (D-35): the limits are made up, the score is a rule on past data, and there is no ground truth for a right investigation.
Not modelled: analyst time, urgency and staff expertise.
"""

from __future__ import annotations

import pandas as pd

from ..planner import evaluate as ev
from ..planner import solver as sv
from ..planner.model import Problem
from ..planner.report import NOTE
from ..planner.solver import Result

SOLVER_NAMES = {"greedy": "Greedy (best score first)", "backtracking": "Plain backtracking", "optimized": "Optimised exact search"}
BACKTRACKING_NODE_CAP = 300_000     # the page stays responsive; a capped search is reported as timed out, never as optimal
NOT_MODELLED = "Not modelled: analyst time, urgency and the expertise of the staff. A real planner would need all three."
STANDING_NOTE = NOTE


def limits_overrides(k: int, per_region: int, per_category: int, min_reports: int, window: int | None = None) -> dict:
    if min(k, per_region, per_category, min_reports) < 1:
        raise ValueError("every limit must be at least 1")
    over = {"max_items": int(k), "max_per_region": int(per_region), "max_per_category": int(per_category), "min_reports": int(min_reports)}
    if window is not None:
        over["window_months"] = int(window)
    return over


def run(world, cfg: dict, month: str, solver: str = "optimized", overrides: dict | None = None, graph=None) -> tuple[Problem, Result]:
    """Build the problem for one planning month and solve it. Raises ValueError if the month has no candidates or the solver is unknown."""
    if solver not in SOLVER_NAMES:
        raise ValueError(f"unknown solver {solver!r}")
    cfg2 = ev.with_overrides(cfg, **(overrides or {}))
    problem = ev.make_problem(world, month, cfg2, graph=graph)
    if not problem.items:
        raise ValueError(f"no candidate months for the planning month {month}: the data does not reach back that far or forward to t-7")
    if solver == "backtracking":
        return problem, sv.backtracking(problem, max_nodes=BACKTRACKING_NODE_CAP)
    return problem, sv.SOLVERS[solver](problem)


def plan_frame(problem: Problem, result: Result) -> pd.DataFrame:
    """The chosen items, best first, with the parts of the score and the supporting report ACNs."""
    rows = []
    for iid in sorted(result.plan, key=lambda i: -problem.by_id[i].score):
        it = problem.by_id[iid]
        rows.append({"region": it.region, "category": it.category, "month": it.month, "reports": it.n_reports, "score": it.score, "excess (SD)": it.excess_sd,
                     "excess part": it.components.get("excess"), "theme part": it.components.get("theme"), "theme": it.theme_label or "",
                     "elevated (D-4 rule)": it.elevated, "acns": list(it.acns), "supporting ACNs": ", ".join(it.acns[:5])})
    return pd.DataFrame(rows, columns=["region", "category", "month", "reports", "score", "excess (SD)", "excess part", "theme part", "theme",
                                       "elevated (D-4 rule)", "acns", "supporting ACNs"])


def candidate_frame(problem: Problem) -> pd.DataFrame:
    """Every candidate, eligible or not, with why an ineligible one was left out. Sorted by series then month, not by score."""
    rows = []
    for it in problem.items:
        why = problem.ineligible_reasons(it)
        rows.append({"region": it.region, "category": it.category, "month": it.month, "reports": it.n_reports, "score": it.score, "eligible": not why,
                     "why not": "; ".join(why)})
    return pd.DataFrame(rows, columns=["region", "category", "month", "reports", "score", "eligible", "why not"]).sort_values(
        ["region", "category", "month"]).reset_index(drop=True)


def compare_solvers(problem: Problem) -> pd.DataFrame:
    """All three searches on one problem: plan score, nodes searched, time, and whether the plan passes every constraint."""
    rows = []
    for name in ("greedy", "backtracking", "optimized"):
        r = sv.backtracking(problem, max_nodes=BACKTRACKING_NODE_CAP) if name == "backtracking" else sv.SOLVERS[name](problem)
        rows.append({"solver": SOLVER_NAMES[name], "plan score": r.score, "items": len(r.plan), "nodes": r.nodes, "seconds": round(r.seconds, 4),
                     "timed out": r.timed_out, "valid": not r.violations})
    return pd.DataFrame(rows)


def sensitivity_to_limits(world, cfg: dict, month: str, base: dict, solver: str = "optimized", graph=None) -> pd.DataFrame:
    """How much the plan changes when ONE limit moves by one: items kept from the base plan, for K, per region, per category and minimum reports.
    This is the live version of the saved stability table, for the month on the page."""
    problem, res = run(world, cfg, month, solver, base, graph)
    base_items = set(res.plan)
    changes = {"K (items in total)": ("max_items", [-2, 2]), "per region": ("max_per_region", [-1, 1]),
               "per category": ("max_per_category", [-1, 1]), "minimum reports": ("min_reports", [-1, 1])}
    rows = []
    for name, (key, deltas) in changes.items():
        for dlt in deltas:
            val = base[key] + dlt
            if val < 1:
                continue
            try:
                p2, r2 = run(world, cfg, month, solver, {**base, key: val}, graph)
            except ValueError:
                continue
            ids1 = {(p2.by_id[i].region, p2.by_id[i].category, p2.by_id[i].month) for i in r2.plan}
            ids0 = {(problem.by_id[i].region, problem.by_id[i].category, problem.by_id[i].month) for i in base_items}
            kept = len(ids0 & ids1) / len(ids0) if ids0 else None
            rows.append({"change": name, "from": base[key], "to": val, "items kept": kept, "plan score": r2.score})
    return pd.DataFrame(rows, columns=["change", "from", "to", "items kept", "plan score"])


def planning_months(cfg: dict) -> list[str]:
    return ev.planning_months(cfg)
