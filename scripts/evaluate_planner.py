"""Phase 6: evaluate the investigation planner (D-35). No ground truth exists, so this is a solver and stability evaluation, never an accuracy.

    py scripts/evaluate_planner.py

Compares greedy, plain backtracking and the optimised search on every planning month of the forecast test period, checks that every plan passes
`check` and that the two exact searches agree, measures how stable the plan is when the limits, the weights and the window move, and runs a small
hindsight sanity check. Writes docs/results/phase6_planner_eval.md and the raw rows to data/processed/planner/ (gitignored).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.config import load_config, resolve  # noqa: E402
from ahis.planner import evaluate as ev  # noqa: E402


def main() -> None:
    cfg = load_config()
    print("loading the reports, the counts and the labels ...")
    world = ev.load_world(cfg)
    months = ev.planning_months(cfg)
    print(f"{len(world.series)} series; {len(months)} planning months {months[0]}..{months[-1]}")

    rows = ev.compare_solvers(world, months, cfg)
    s = ev.summarize_solvers(rows, cfg["assistant"]["evaluation"]["n_boot"], cfg["assistant"]["evaluation"]["seed"])
    df = pd.DataFrame(rows)
    piv = df.pivot(index="month", columns="solver", values="score")
    mismatch = piv[(piv["backtracking"] - piv["optimized"]).abs() > 1e-9]
    unfinished = df[(df["solver"] == "backtracking") & df["timed_out"]]
    print(f"exact searches disagree in {len(mismatch)} months; backtracking timed out in {len(unfinished)}; invalid plans {int(df['violations'].sum())}")
    if len(mismatch) and len(unfinished) == 0:
        sys.exit("The two exact searches disagree on a finished month: a solver bug, stopping.")

    settings = ev.settings_comparison(world, months, cfg, cfg["assistant"]["evaluation"]["n_boot"], cfg["assistant"]["evaluation"]["seed"])
    for r in settings:
        if sum(b["violations"] for b in r["summary"]["by_solver"].values()):
            sys.exit(f"An invalid plan under the setting {r['setting']}: a solver bug, stopping.")
    stab = ev.stability(world, months, cfg)
    hind = ev.hindsight(world, months, cfg)

    out = resolve(cfg["planner"]["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df.assign(plan=df["plan"].map(json.dumps)).to_csv(out / "solver_rows.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"solvers": s, "settings": settings, "stability": stab, "hindsight": hind}, indent=2, default=str), encoding="utf-8")
    md = resolve("docs/results") / "phase6_planner_eval.md"
    md.write_text(ev.to_markdown(cfg, s, stab, hind, rows, settings), encoding="utf-8")
    for name, b in s["by_solver"].items():
        print(f"  {name:13s} mean score {b['mean_score']:.3f}; at the best score in {b['optimal_months']} of {s['months']}; mean nodes {b['mean_nodes']:.0f}; "
              f"mean seconds {b['mean_seconds']:.4f}; timed out {b['timed_out']}; invalid {b['violations']}")
    print(f"wrote {md}")


if __name__ == "__main__":
    main()
