"""Plain-text description of a plan: every chosen item with its score parts and its evidence, and the standing note (D-35)."""

from __future__ import annotations

from collections import Counter

from .model import Problem
from .solver import Result

NOTE = ("Illustrative limits, not validated: they are not real investigator capacities. The priority is a scoring rule applied to past data, not a measure of risk "
        "and not a forecast; it does not say that one series is riskier than another. A graph path, where one is shown, is an association between labels, not proof of causation.")


def _item_lines(rank: int, it, max_acns: int) -> list[str]:
    c = it.components
    head = f"{rank}. {it.region} / {it.category.replace('_', ' ')}, {it.month}: score {it.score:.2f} (excess {c['excess']:.2f}, theme {c['theme']:.2f}, graph {c['graph']:.2f})"
    if it.baseline_mean is not None:
        base = (f"   {it.n_reports} reports; the series' trailing mean is {it.baseline_mean:.1f} (SD {it.baseline_sd:.1f}), so the month is {it.excess_sd:.1f} SD above it"
                + (" and elevated (D-4 rule)" if it.elevated else ", not elevated"))
    else:
        base = f"   {it.n_reports} reports; no baseline"
    out = [head, base]
    if it.theme_label and it.theme_share > 0:
        out.append(f"   theme: the share of reports labelled {it.theme_label} is {it.theme_share * 100:.0f} points above the series' earlier months")
    if it.graph_path:
        out.append("   graph path (association): " + " -> ".join(it.graph_path)
                   + "  (the hazard category at the end comes from the analysts' codes, the other labels are classifier output)")
    shown = it.acns[:max_acns]
    out.append(f"   supporting reports (ACN): {', '.join(shown)}" + (f" and {len(it.acns) - len(shown)} more" if len(it.acns) > len(shown) else ""))
    return out


def describe_plan(problem: Problem, result: Result, planning_month: str, max_acns: int = 5) -> str:
    lim = problem.limits
    months = sorted({i.month for i in problem.items})
    L = [f"Plan for {planning_month} (candidate months {months[0]} to {months[-1]}, the latest complete ones), solver: {result.solver}",
         f"Limits: at most {lim.k} items, {lim.per_region} per region, {lim.per_category} per hazard category, at least {lim.min_reports} reports each, one per series.",
         f"{len(problem.items)} candidates, {sum(i.score > 0 for i in problem.eligible)} eligible with a positive score.", ""]
    if not result.plan:
        L.append("No plan: no candidate is eligible (a series needs a defined baseline and at least the minimum number of reports in its month).")
    for rank, iid in enumerate(sorted(result.plan, key=lambda i: -problem.by_id[i].score), 1):
        L += _item_lines(rank, problem.by_id[iid], max_acns)
    if result.plan:
        reg = Counter(problem.by_id[i].region for i in result.plan)
        L += ["", f"Total score {result.score:.2f}; {len(result.plan)} items; per region: " + ", ".join(f"{r} {n}" for r, n in sorted(reg.items()))
              + f". Constraint check: {'passed' if not result.violations else 'FAILED: ' + '; '.join(result.violations)}."]
    rest = sorted((i for i in problem.eligible if i.score > 0 and i.item_id not in result.plan), key=lambda i: -i.score)[:3]
    if rest:
        L += ["", "Next best eligible items that were not chosen (a limit or a better item took the slot): "
              + "; ".join(f"{i.region} / {i.category.replace('_', ' ')} {i.month} ({i.score:.2f})" for i in rest)]
    L += ["", NOTE]
    return "\n".join(L)
