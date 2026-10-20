"""Phase 0 go/no-go: is there enough data per airport-month to forecast hazard elevation?

    python scripts/sparsity_report.py                                   # uses the real clean table
    python scripts/sparsity_report.py --clean data/interim/synthetic_clean.csv --tag synthetic

Writes data/processed/sparsity_series[_tag].csv and sparsity_report[_tag].md.
Thresholds live in configs/project.yaml and are PROPOSALS (docs/decisions.md, D-4).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.asrs import loader, taxonomy  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402
from ahis.forecasting import sparsity as sp  # noqa: E402


def _table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", default=cfg["data"]["clean_path"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    df = loader.read_clean(resolve(a.clean))
    synthetic = df["narrative"].str.startswith("SYNTHETIC REPORT").any()
    cats = cfg["forecasting"].get("categories") or taxonomy.hazard_category_names()
    start, end = cfg["data"]["date_range"]["start"], cfg["data"]["date_range"]["end"]
    airports = cfg["data"]["airports"] or None
    group_by_region = cfg["data"].get("airport_grouping") == "faa_region"

    wide = sp.monthly_counts(df, cats, start, end, airports=airports,
                              top_n=cfg["data"]["top_n_airports"], group_by_region=group_by_region)
    test_start = str(pd.Period(cfg["splits"]["val_end"], "M") + 1)
    summary = sp.series_summary(wide, cfg["forecasting"]["target"], test_start)
    res = sp.evaluate_feasibility(summary, cfg["sparsity"])
    cov = sp.coverage_stats(df[(df["month"] >= start) & (df["month"] <= end)])
    viable = res["viable"]

    suffix = f"_{a.tag}" if a.tag else ""
    outdir = resolve("data/processed")
    outdir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(outdir / f"sparsity_series{suffix}.csv", index=False)

    L = ["# Phase 0 sparsity report", ""]
    if synthetic:
        L += ["> **SYNTHETIC DATA. The verdict below is meaningless.** This only proves the code runs.", ""]
    airport_desc = ("pooled into FAA regions" if group_by_region
                    else "explicit list" if airports
                    else "top " + str(cfg["data"]["top_n_airports"]) + " by report count")
    L += [f"Date range: {start} to {end}. Test period starts {test_start}. "
          f"Airports: {airport_desc}.", "",
          "## Coverage", "",
          f"- Reports in range: {cov['reports']:,}",
          f"- With a resolved airport: {cov['airport_resolved']:,} ({cov['airport_resolved_share']:.1%})",
          f"- Mapped to at least one candidate hazard category: {cov['with_hazard_category']:,} "
          f"({cov['with_hazard_category_share']:.1%})", "",
          f"## Verdict: **{res['verdict']}**", ""]
    L += _table(["check", "value", "needed", "pass"],
                [[k, v[0], f">= {v[1]}", "yes" if v[2] else "NO"] for k, v in res["checks"].items()])
    L += ["", "Thresholds are proposals from configs/project.yaml, not rules.", "", "## By hazard category", ""]
    rows = []
    for cat in cats:
        s = summary[summary["category"] == cat]
        v = viable[viable["category"] == cat] if len(viable) else viable
        rows.append([cat, len(s), len(v), int(s["total_reports"].sum()),
                     f"{v['elevated_rate'].mean():.2f}" if len(v) else "-", int(v["test_positives"].sum()) if len(v) else 0])
    L += _table(["category", "series", "viable series", "reports", "mean elevated rate (viable)", "test positives (viable)"], rows)
    L += ["", "## Top airports by viable series", ""]
    if len(viable):
        top = viable.groupby("airport").agg(viable_series=("category", "count"), reports=("total_reports", "sum")) \
                    .sort_values(["viable_series", "reports"], ascending=False).head(15)
        L += _table(["airport", "viable series", "reports"], [[i, r.viable_series, r.reports] for i, r in top.iterrows()])
    else:
        L.append("No viable series.")
    if res["verdict"] == "NO-GO":
        L += ["", "## What to do about a NO-GO", ""] + [f"- {t}" for t in sp.NO_GO_ADVICE]
    (outdir / f"sparsity_report{suffix}.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    print("\n".join(L))
    print(f"\nWrote {outdir / f'sparsity_report{suffix}.md'} and sparsity_series{suffix}.csv")


if __name__ == "__main__":
    main()
