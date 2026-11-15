"""Evaluation of the planner (D-35). There is NO ground truth for "the right investigation", so nothing here is an accuracy. It measures only:

  * the solvers: score, nodes visited and run time of greedy, plain backtracking and the optimised search on real planning months, and whether every
    plan passes `check` (a solver that matches exhaustive search proves the solver is right, not that the plan is useful);
  * stability: how much the plan changes when the limits, the weights or the window move a little;
  * a hindsight sanity check, small and not evidence of value: how often the chosen series were elevated in the first month after the window.
Intervals bootstrap over planning months.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..asrs import loader
from ..config import resolve
from ..eval import metrics
from ..forecasting import dataset as ds
from . import candidates as cd
from . import scoring as sc
from . import solver as sv
from .model import Limits, Problem


@dataclass
class World:
    wide: pd.DataFrame
    reports: pd.DataFrame
    series: list[tuple[str, str]]
    labels: dict | None
    index: dict
    target: dict                   # (region, category, month) -> 1 if the series was elevated that month (D-4), only where it is defined


def load_world(cfg: dict, with_labels: bool = True) -> World:
    df = loader.read_clean(resolve(cfg["data"]["clean_path"]))
    reports = cd.report_table(df, cfg)
    wide = cd.counts_from_reports(reports, cfg)
    series = cd.viable_series(wide, cfg)
    labels = None
    path = resolve(cfg["labelling"]["out_dir"]) / "labels_long.csv"
    if with_labels and path.exists():
        labels = cd.label_sets(pd.read_csv(path, usecols=["acn", "axis", "label", "predicted"]))
    data, _ = ds.build_dataset(wide, cfg)
    target = {(r, c, m): int(t) for r, c, m, t in zip(data["region"], data["category"], data["month"], data["target"])}
    idx = reports.groupby(["region", "category", "month"])["acn"].apply(list).to_dict()
    return World(wide, reports, series, labels, idx, target)


def with_overrides(cfg: dict, **over) -> dict:
    """A copy of the config whose planner section has the given values replaced (weights may be a partial dict)."""
    c = copy.deepcopy(cfg)
    for k, v in over.items():
        if k == "weights":
            c["planner"]["weights"].update(v)
        else:
            c["planner"][k] = v
    return c


def make_problem(world: World, planning_month: str, cfg: dict, graph=None) -> Problem:
    items = cd.build_candidates(planning_month, world.wide, world.reports, world.series, cfg, labels=world.labels, _index=world.index)
    sc.score_items(items, cfg, graph=graph)
    return Problem(items, Limits.from_config(cfg))


def planning_months(cfg: dict) -> list[str]:
    """The planning months of the evaluation: the forecast test period (after splits.val_end, up to the last data month)."""
    return [str(m) for m in pd.period_range(pd.Period(cfg["splits"]["val_end"], "M") + 1, cfg["data"]["date_range"]["end"], freq="M")]


# ---- the solvers ---------------------------------------------------------------------------------------------------------------

MAX_NODES = 2_000_000          # plain backtracking is stopped after this many nodes and reported as timed out


def compare_solvers(world: World, months: list[str], cfg: dict, max_nodes: int = MAX_NODES) -> list[dict]:
    rows = []
    for t in months:
        p = make_problem(world, t, cfg)
        for name, run in (("greedy", sv.greedy), ("backtracking", lambda q: sv.backtracking(q, max_nodes)), ("optimized", sv.optimized),
                          ("optimized_cold", lambda q: sv.optimized(q, warm_start=False))):
            r = run(p)
            rows.append({"month": t, "solver": name, "candidates": len(p.items), "eligible": sum(i.score > 0 for i in p.eligible), "score": r.score,
                         "nodes": r.nodes, "seconds": r.seconds, "optimal": r.optimal, "timed_out": r.timed_out, "violations": len(r.violations),
                         "plan": r.plan})
    return rows


def summarize_solvers(rows: list[dict], n_boot: int = 1000, seed: int = 42) -> dict:
    df = pd.DataFrame(rows)
    best = df.groupby("month")["score"].max()
    out = {"months": int(df["month"].nunique()), "by_solver": {}}
    for name, g in df.groupby("solver"):
        g = g.set_index("month")
        gap = ((best.loc[g.index] - g["score"]) / best.loc[g.index].where(best.loc[g.index] > 0, np.nan)).fillna(0.0)
        out["by_solver"][name] = {
            "mean_score": float(g["score"].mean()), "optimal_months": int((gap.abs() < 1e-9).sum()), "mean_gap": float(gap.mean()),
            "gap_ci": _ci(gap.to_numpy(), n_boot, seed), "mean_nodes": float(g["nodes"].mean()), "median_nodes": float(g["nodes"].median()),
            "max_nodes": int(g["nodes"].max()), "mean_seconds": float(g["seconds"].mean()), "timed_out": int(g["timed_out"].sum()),
            "violations": int(g["violations"].sum())}
    return out


SETTINGS = [("baseline (K 5, m 2, n 2)", {}), ("tight (K 5, m 1, n 1)", {"max_per_region": 1, "max_per_category": 1}),
            ("region-tight (K 5, m 1, n 2)", {"max_per_region": 1}), ("larger plan (K 7, m 2, n 2)", {"max_items": 7}),
            ("loose (K 7, m 3, n 3)", {"max_items": 7, "max_per_region": 3, "max_per_category": 3}),
            ("small and tight (K 4, m 1, n 1, s 2)", {"max_items": 4, "max_per_region": 1, "max_per_category": 1, "min_reports": 2})]


def settings_comparison(world: World, months: list[str], cfg: dict, n_boot: int = 1000, seed: int = 42) -> list[dict]:
    """The solver comparison again under several limits: where the limits bind, greedy stops being optimal and the plain search gets expensive."""
    out = []
    for label, over in SETTINGS:
        rows = compare_solvers(world, months, with_overrides(cfg, **over))
        out.append({"setting": label, "summary": summarize_solvers(rows, n_boot, seed)})
    return out


def _ci(values: np.ndarray, n_boot: int, seed: int) -> list[float] | None:
    if len(values) < 2:
        return None
    r = metrics.bootstrap_ci(values, n_boot=n_boot, seed=seed)
    return [r["lo"], r["hi"]]


# ---- stability -----------------------------------------------------------------------------------------------------------------

VARIATIONS = [("limit K (items in total)", "max_items", [3, 7]), ("limit m (per region)", "max_per_region", [1, 3]),
              ("limit n (per category)", "max_per_category", [1, 3]), ("minimum reports s", "min_reports", [2, 5]),
              ("window (months)", "window_months", [2, 4])]
WEIGHT_VARIATIONS = [("theme weight", "theme_share", [0.0, 1.0])]


def _plan(world, t, cfg) -> list[str]:
    return sv.optimized(make_problem(world, t, cfg)).plan


def stability(world: World, months: list[str], cfg: dict, n_boot: int = 1000, seed: int = 42) -> list[dict]:
    """For each variation, the share of the baseline plan's items (and of its series) that are still in the plan, averaged over months."""
    base = {t: _plan(world, t, cfg) for t in months}
    rows = []
    specs = [(label, {key: v}, f"{key}={v}") for label, key, vals in VARIATIONS for v in vals]
    specs += [(label, {"weights": {key: v}}, f"{key}={v}") for label, key, vals in WEIGHT_VARIATIONS for v in vals]
    for label, over, setting in specs:
        c = with_overrides(cfg, **over)
        item_kept, series_kept = [], []
        for t in months:
            if not base[t]:
                continue
            new = _plan(world, t, c)
            item_kept.append(len(set(base[t]) & set(new)) / len(base[t]))
            series_kept.append(len({i.rsplit("|", 1)[0] for i in base[t]} & {i.rsplit("|", 1)[0] for i in new}) / len({i.rsplit("|", 1)[0] for i in base[t]}))
        rows.append({"what": label, "setting": setting, "months": len(item_kept), "items_kept": float(np.mean(item_kept)), "items_ci": _ci(np.array(item_kept), n_boot, seed),
                     "series_kept": float(np.mean(series_kept)), "series_ci": _ci(np.array(series_kept), n_boot, seed)})
    return rows


# ---- hindsight sanity check ----------------------------------------------------------------------------------------------------

def hindsight(world: World, months: list[str], cfg: dict) -> dict:
    """How many of the series chosen in each plan were elevated (D-4) in the first month after the window, against all candidate series that month.
    Small numbers and a made-up score: a sanity check only, not evidence that the plan is useful."""
    lag = cfg["forecasting"]["asrs_filing_lag_months"]
    chosen = [0, 0]
    pool = [0, 0]
    for t in months:
        nxt = str(pd.Period(t, "M") - lag)                          # t-6: the month after the last complete month t-7
        plan = _plan(world, t, cfg)
        for i in plan:
            r, c, _ = i.split("|")
            v = world.target.get((r, c, nxt))
            if v is not None:
                chosen[0] += v
                chosen[1] += 1
        for r, c in world.series:
            v = world.target.get((r, c, nxt))
            if v is not None:
                pool[0] += v
                pool[1] += 1
    return {"chosen_elevated": chosen[0], "chosen_n": chosen[1], "all_elevated": pool[0], "all_n": pool[1],
            "chosen_rate": chosen[0] / chosen[1] if chosen[1] else None, "all_rate": pool[0] / pool[1] if pool[1] else None}


# ---- the written tables ------------------------------------------------------------------------------------------------------------

def _f(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def to_markdown(cfg: dict, solver_summary: dict, stab: list[dict], hind: dict, rows: list[dict], settings: list[dict] | None = None) -> str:
    pc = cfg["planner"]
    L = ["# Phase 6 planner evaluation (generated)", "",
         "Generated by `scripts/evaluate_planner.py`. Real data only. **The limits and weights are illustrative (D-35), the score is a rule and not a measure of risk, and "
         "there is no ground truth for \"the right investigation\", so nothing here is an accuracy.** Intervals are 95% bootstrap intervals over planning months.", "",
         f"Settings: K = {pc['max_items']} items, at most {pc['max_per_region']} per region and {pc['max_per_category']} per hazard category, at least {pc['min_reports']} reports, "
         f"window of {pc['window_months']} complete months (at most t-7), baseline {pc['baseline_months']} months, weights {pc['weights']}. "
         f"{solver_summary['months']} planning months (the forecast test period).", "",
         "## Solvers (same problem, three searches)", "",
         "| solver | mean plan score | months at the best score | mean gap to the best [95%] | mean nodes | median nodes | max nodes | mean seconds | timed out | invalid plans |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("greedy", "backtracking", "optimized", "optimized_cold"):
        s = solver_summary["by_solver"][name]
        gap = f"{_f(s['mean_gap'])} [{_f(s['gap_ci'][0])}, {_f(s['gap_ci'][1])}]" if s["gap_ci"] else _f(s["mean_gap"])
        L.append(f"| {name} | {_f(s['mean_score'])} | {s['optimal_months']} of {solver_summary['months']} | {gap} | {s['mean_nodes']:.0f} | {s['median_nodes']:.0f} | "
                 f"{s['max_nodes']} | {_f(s['mean_seconds'], 4)} | {s['timed_out']} | {s['violations']} |")
    L += ["", "`optimized_cold` is the optimised search without the greedy plan as its starting point (it shows how much of the saving comes from forward checking, "
          "variable ordering and the bound, not from the start). A node is one value tried for one variable (an item or \"skip\"); greedy counts the items it looked at. The two exact searches must reach the same best score; "
          "\"months at the best score\" is the number of months in which a solver's plan equals the best plan score found.", ""]
    if settings:
        L += ["## The same comparison under other limits", "",
              f"Where the limits bind, greedy stops being optimal and plain backtracking gets expensive (it is stopped after {MAX_NODES:,} nodes and counted as timed out). "
              "A solver is \"at best\" in a month when its plan reaches the best score found by any solver.", "",
              "| limits | greedy at best | greedy mean gap | plain backtracking: mean nodes, timed out | optimised: mean nodes | optimised without the greedy start: mean nodes | optimised at best |", "|---|---|---|---|---|---|---|"]
        for r in settings:
            b = r["summary"]["by_solver"]
            n = r["summary"]["months"]
            L.append(f"| {r['setting']} | {b['greedy']['optimal_months']} of {n} | {_f(b['greedy']['mean_gap'])} | {b['backtracking']['mean_nodes']:.0f}, {b['backtracking']['timed_out']} | "
                     f"{b['optimized']['mean_nodes']:.0f} | {b['optimized_cold']['mean_nodes']:.0f} | {b['optimized']['optimal_months']} of {n} |")
        L.append("")
    L += ["## Stability: how much does the plan change when the settings move?", "",
          "Share of the baseline plan's items (and of its series) that are still chosen after changing one setting, averaged over months.", "",
          "| setting changed | to | months | items kept [95%] | series kept [95%] |", "|---|---|---|---|---|"]
    for r in stab:
        ic = f"[{_f(r['items_ci'][0], 2)}, {_f(r['items_ci'][1], 2)}]" if r["items_ci"] else ""
        sc_ = f"[{_f(r['series_ci'][0], 2)}, {_f(r['series_ci'][1], 2)}]" if r["series_ci"] else ""
        L.append(f"| {r['what']} | {r['setting']} | {r['months']} | {_f(r['items_kept'], 2)} {ic} | {_f(r['series_kept'], 2)} {sc_} |")
    L += ["", "## Hindsight sanity check (not evidence of value)", "",
          f"Of the {hind['chosen_n']} chosen series-months, {hind['chosen_elevated']} ({_f(hind['chosen_rate'], 2)}) were elevated in the first month after the window; "
          f"of all {hind['all_n']} candidate series-months in the same months, {hind['all_elevated']} ({_f(hind['all_rate'], 2)}). Small numbers, overlapping months, "
          "and the plan itself favours series that were already elevated, so a difference here says almost nothing.", ""]
    return "\n".join(L) + "\n"
