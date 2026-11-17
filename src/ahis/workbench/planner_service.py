"""The investigation planner for the interface (Phase 6, D-35), with the user's own limits.

A constraint-optimisation problem: from the candidate series-months of the latest complete months, choose at most K to look at, within
per-region and per-category limits and a minimum number of supporting reports, so the total priority score is highest. The solvers are the
project's own (greedy, plain backtracking, an optimised search). The limits come from the user; the defaults are the project's illustrative
ones. The score is a rule on past counts, not a measure of risk, and the plan is not validated: there is no ground truth for the right
investigation. Every response carries that note.
"""

from __future__ import annotations

import copy
from datetime import date

import pandas as pd

from ..planner import evaluate as ev
from ..planner import solver as sv
from ..planner.model import check
from ..planner.report import NOTE

LIMIT_BOUNDS = {"max_items": (1, 12), "max_per_region": (1, 6), "max_per_category": (1, 6), "min_reports": (1, 10), "window_months": (1, 6)}
SOLVER_NAMES = {"greedy": "Greedy", "backtracking": "Plain backtracking", "optimized": "Optimised search"}
BACKTRACK_NODE_CAP = 300_000     # the plain search is stopped here so a loose setting cannot hang the page


def _clean(v):
    return None if v is None or (isinstance(v, float) and v != v) else v


class PlannerService:
    def __init__(self, world, cfg: dict, graph=None, store=None):
        self.world, self.cfg, self.graph, self.store = world, cfg, graph, store

    def defaults(self) -> dict:
        p = self.cfg["planner"]
        return {k: int(p[k]) for k in LIMIT_BOUNDS} | {"weights": dict(p["weights"])}

    def months(self) -> dict:
        """Planning months the data can support: candidates are at most t-7, so t runs up to the last data month plus 7."""
        last = pd.Period(self.cfg["data"]["date_range"]["end"], "M")
        lag = int(self.cfg["forecasting"]["asrs_filing_lag_months"])
        first = pd.Period(self.cfg["splits"]["val_end"], "M") - 24
        latest = last + lag + 1
        today = pd.Period(date.today(), "M")
        default = min(max(today, first), latest)
        return {"first": str(first), "last": str(latest), "default": str(default), "data_ends": str(last), "filing_lag": lag}

    def _cfg(self, limits: dict) -> dict:
        over = {}
        for k, (lo, hi) in LIMIT_BOUNDS.items():
            if limits.get(k) is not None:
                v = int(limits[k])
                if not lo <= v <= hi:
                    raise ValueError(f"{k} must be between {lo} and {hi}")
                over[k] = v
        w = limits.get("weights")
        if w:
            over["weights"] = {k: float(v) for k, v in w.items() if k in ("excess_sd", "theme_share", "graph_path")}
        return ev.with_overrides(self.cfg, **over)

    def _item(self, it, rank: int | None = None, with_reports: bool = True) -> dict:
        d = {"item_id": it.item_id, "region": it.region, "category": it.category, "month": it.month, "n_reports": it.n_reports,
             "baseline_mean": _clean(it.baseline_mean), "baseline_sd": _clean(it.baseline_sd), "excess_sd": float(it.excess_sd),
             "elevated": bool(it.elevated), "baseline_ok": bool(it.baseline_ok), "theme_label": it.theme_label, "theme_share": float(it.theme_share),
             "score": float(it.score), "components": {k: float(v) for k, v in (it.components or {}).items()}, "acns": [str(a) for a in it.acns[:8]],
             "n_acns": len(it.acns), "graph_path": it.graph_path}
        if rank is not None:
            d["rank"] = rank
        if with_reports and self.store is not None:
            d["reports"] = [{k: r[k] for k in ("acn", "month", "snippet", "human_codes")} for r in self.store.many(d["acns"][:5])]
        return d

    def plan(self, month: str, limits: dict | None = None, solver: str = "optimized", use_graph: bool = False, compare: bool = True) -> dict:
        if solver not in SOLVER_NAMES:
            raise ValueError(f"solver must be one of {sorted(SOLVER_NAMES)}")
        limits = dict(limits or {})
        if use_graph:
            limits.setdefault("weights", {})["graph_path"] = float(limits.get("weights", {}).get("graph_path") or 0.5)
        cfg = self._cfg(limits)
        problem = ev.make_problem(self.world, month, cfg, graph=self.graph if use_graph else None)
        if not problem.items:
            raise ValueError(f"no candidate months for the planning month {month}: the data does not reach back that far or forward to t-7")
        run = {"greedy": sv.greedy, "backtracking": lambda p: sv.backtracking(p, BACKTRACK_NODE_CAP), "optimized": sv.optimized}[solver]
        res = run(problem)
        chosen = [problem.by_id[i] for i in res.plan]
        chosen.sort(key=lambda i: -i.score)
        out = {"month": month, "candidate_months": sorted({i.month for i in problem.items}), "solver": solver, "solver_name": SOLVER_NAMES[solver],
               "limits": {k: int(cfg["planner"][k]) for k in LIMIT_BOUNDS}, "weights": dict(cfg["planner"]["weights"]),
               "plan": [self._item(i, n + 1) for n, i in enumerate(chosen)], "total_score": float(res.score), "valid": not check(res.plan, problem),
               "violations": check(res.plan, problem), "n_candidates": len(problem.items), "n_eligible": sum(i.score > 0 for i in problem.eligible),
               "stats": {"nodes": res.nodes, "seconds": round(res.seconds, 4), "optimal": res.optimal, "timed_out": res.timed_out},
               "candidates": [self._item(i, with_reports=False) | {"eligible": not problem.ineligible_reasons(i), "why_not": problem.ineligible_reasons(i)}
                              for i in sorted(problem.items, key=lambda i: (i.region, i.category, i.month))],
               "note": NOTE}
        if compare:
            rows = {}
            for name, fn in (("greedy", sv.greedy), ("backtracking", lambda p: sv.backtracking(p, BACKTRACK_NODE_CAP)), ("optimized", sv.optimized)):
                r = fn(problem)
                rows[name] = {"name": SOLVER_NAMES[name], "score": float(r.score), "nodes": r.nodes, "seconds": round(r.seconds, 4),
                              "optimal": r.optimal, "timed_out": r.timed_out, "valid": not check(r.plan, problem)}
            best = max(r["score"] for r in rows.values())
            for r in rows.values():
                r["at_best"] = abs(r["score"] - best) < 1e-9
            out["comparison"] = rows
        return out
