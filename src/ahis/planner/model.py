"""The planning problem (D-35): choose up to K candidate items that satisfy every constraint and have the best total score.

A constraint optimisation problem. The limits are ILLUSTRATIVE (configs/project.yaml `planner:`), not real organisation data.

Constraints on a plan:
  1. at most K items in total;
  2. at most m items per region;
  3. at most n items per hazard category;
  4. every item has at least s supporting reports in its month;
  5. every item's baseline is defined (its series has enough history; otherwise the target rule of D-4 is undefined);
  6. at most one item per series (so one series cannot fill the plan on its own);
  and every item must be one of the problem's candidate items, each chosen once. Candidates are complete months by construction (candidates.py).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .candidates import Item


@dataclass(frozen=True)
class Limits:
    k: int
    per_region: int
    per_category: int
    min_reports: int

    @classmethod
    def from_config(cls, cfg: dict) -> "Limits":
        p = cfg["planner"]
        return cls(p["max_items"], p["max_per_region"], p["max_per_category"], p["min_reports"])


class Problem:
    def __init__(self, items: list[Item], limits: Limits):
        self.items = list(items)
        self.limits = limits
        self.by_id = {i.item_id: i for i in self.items}
        if len(self.by_id) != len(self.items):
            raise ValueError("duplicate item ids in the candidate list")
        self.eligible = [i for i in self.items if not self.ineligible_reasons(i)]

    def ineligible_reasons(self, item: Item) -> list[str]:
        out = []
        if not item.baseline_ok:
            out.append("the series has no defined baseline for that month (too little history, or a trailing mean below the minimum)")
        if item.n_reports < self.limits.min_reports:
            out.append(f"only {item.n_reports} supporting reports, at least {self.limits.min_reports} are needed")
        return out

    def score(self, plan: list[str]) -> float:
        return float(sum(self.by_id[i].score for i in plan))


def check(plan: list[str], problem: Problem) -> list[str]:
    """Every violated constraint of a plan (a list of item ids), in words. An empty list means the plan is valid."""
    lim, bad = problem.limits, []
    if len(set(plan)) != len(plan):
        bad.append("an item is chosen more than once")
    unknown = [i for i in plan if i not in problem.by_id]
    if unknown:
        return bad + [f"unknown items: {unknown}"]
    items = [problem.by_id[i] for i in dict.fromkeys(plan)]
    if len(items) > lim.k:
        bad.append(f"{len(items)} items, at most {lim.k} allowed")
    for r, n in Counter(i.region for i in items).items():
        if n > lim.per_region:
            bad.append(f"{n} items in region {r}, at most {lim.per_region} allowed")
    for c, n in Counter(i.category for i in items).items():
        if n > lim.per_category:
            bad.append(f"{n} items in category {c}, at most {lim.per_category} allowed")
    for s, n in Counter(i.series for i in items).items():
        if n > 1:
            bad.append(f"{n} items from the series {s[0]} / {s[1]}, at most 1 allowed")
    for i in items:
        for why in problem.ineligible_reasons(i):
            bad.append(f"{i.item_id}: {why}")
    return bad
