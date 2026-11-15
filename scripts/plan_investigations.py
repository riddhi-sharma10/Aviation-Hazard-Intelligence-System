"""Phase 6: print the investigation plan for one planning month (D-35).

    py scripts/plan_investigations.py --month 2026-05
    py scripts/plan_investigations.py --month 2025-06 --k 3 --per-region 1 --solver greedy
    py scripts/plan_investigations.py --month 2026-05 --graph          # also use the graph path term (weight 0.5 unless --graph-weight)

Candidates are the latest complete months at the planning month (at most t-7, the filing lag of D-8) of the 16 viable forecast series. The limits and
weights are illustrative (configs/project.yaml, planner:), the score is a rule on past data and not a measure of risk, and the planner is not validated.
Every item is printed with its score parts and its supporting report ACNs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.config import load_config  # noqa: E402
from ahis.planner import evaluate as ev, report, solver as sv  # noqa: E402


def main() -> None:
    cfg = load_config()
    pc = cfg["planner"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", default=cfg["data"]["date_range"]["end"], help="the planning month t, YYYY-MM (default: the last data month)")
    ap.add_argument("--solver", choices=sorted(sv.SOLVERS), default="optimized")
    ap.add_argument("--k", type=int, default=pc["max_items"], help="items in total")
    ap.add_argument("--per-region", type=int, default=pc["max_per_region"])
    ap.add_argument("--per-category", type=int, default=pc["max_per_category"])
    ap.add_argument("--min-reports", type=int, default=pc["min_reports"])
    ap.add_argument("--window", type=int, default=pc["window_months"], help="how many latest complete months are candidates")
    ap.add_argument("--graph", action="store_true", help="switch on the graph path term")
    ap.add_argument("--graph-weight", type=float, default=0.5)
    ap.add_argument("--acns", type=int, default=5, help="supporting ACNs shown per item")
    a = ap.parse_args()

    over = {"max_items": a.k, "max_per_region": a.per_region, "max_per_category": a.per_category, "min_reports": a.min_reports, "window_months": a.window}
    if a.graph:
        over["weights"] = {"graph_path": a.graph_weight}
    cfg2 = ev.with_overrides(cfg, **over)
    world = ev.load_world(cfg2)
    graph = None
    if a.graph:
        from ahis.assistant import graph_evidence
        graph, _ = graph_evidence.load()
    problem = ev.make_problem(world, a.month, cfg2, graph=graph)
    if not problem.items:
        sys.exit(f"No candidate months for the planning month {a.month}: the data does not reach back that far or forward to t-7.")
    result = sv.SOLVERS[a.solver](problem)
    print(report.describe_plan(problem, result, a.month, a.acns))


if __name__ == "__main__":
    main()
