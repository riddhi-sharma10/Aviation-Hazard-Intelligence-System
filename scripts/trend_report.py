"""Phase 2 (P1): trend table and plots for the demo, from the real clean table and the label share table.

    python scripts/trend_report.py

Needs data/interim/asrs_clean.csv and data/processed/labels/region_month_shares.csv (scripts/label_corpus.py).
Writes docs/results/phase2_trends.md and docs/results/figures/phase2_*.png.
Counts use reports with a resolved airport in a named FAA region (the same pool as the forecasting series).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.asrs import loader  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402
from ahis.data import airports  # noqa: E402

FIG = ROOT / "docs" / "results" / "figures"


def md_table(t: pd.DataFrame, index: bool = True) -> list[str]:
    t = t.reset_index() if index else t
    return ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)] + \
           ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]


def main() -> None:
    cfg = load_config()
    lo, hi = cfg["data"]["date_range"]["start"], cfg["data"]["date_range"]["end"]
    cats = cfg["forecasting"]["categories"]
    df = loader.read_clean(resolve(cfg["data"]["clean_path"]))
    df = df[df["airport_resolved"] & (df["month"] >= lo) & (df["month"] <= hi)].copy()
    df["region"] = df["airport"].map(airports.faa_region)
    df = df[df["region"] != "Other"]
    ex = df[["region", "month", "hazard_categories"]].explode("hazard_categories")
    ex = ex[ex["hazard_categories"].isin(cats)].rename(columns={"hazard_categories": "category"})
    ex["year"] = ex["month"].str[:4]

    FIG.mkdir(parents=True, exist_ok=True)
    md = ["# Phase 2 trends (real ASRS data, 2018-01 to 2026-05)", "",
          f"{len(df):,} reports with a resolved airport in a named FAA region. A report counts toward every hazard "
          "category it maps to. These are counts of filed reports, not of incidents.", ""]

    by_year = ex.groupby(["category", "year"]).size().unstack(fill_value=0)
    md += ["## Reports per category per year (all regions)", "", *md_table(by_year), ""]
    by_region = ex.groupby(["region", "category"]).size().unstack(fill_value=0)[cats]
    md += ["## Reports per region and category (whole period)", "", *md_table(by_region), ""]

    # fig 1: monthly counts per category
    monthly = ex.groupby(["month", "category"]).size().unstack(fill_value=0).reindex(columns=cats)
    fig, ax = plt.subplots(figsize=(9, 4))
    for c in cats:
        ax.plot(range(len(monthly)), monthly[c].to_numpy(), label=c, linewidth=1.2)
    ticks = list(range(0, len(monthly), 12))
    ax.set_xticks(ticks, [monthly.index[i] for i in ticks], rotation=45)
    ax.set(ylabel="reports per month", title="ASRS reports per hazard category (resolved airports, FAA regions)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "phase2_category_monthly.png", dpi=130)
    plt.close(fig)

    # fig 2: share of reports carrying the most common contributing factors, classifier vs human codes
    sp = resolve("data/processed/labels/region_month_shares.csv")
    if sp.exists():
        sh = pd.read_csv(sp)
        md += ["## Contributing-factor shares", "",
               "Mean share of reports per month (weighted by reports per region-month). `cf_share_` is the mean "
               "classifier probability, `gold_cf_share_` the share of reports the ASRS analysts coded with the label. "
               "Train-period values are out-of-fold (docs/results/phase2_labelling_check.md).", ""]
        w = sh["n_reports"]
        cols = [c for c in sh.columns if c.startswith("cf_share_")]
        top = sorted(cols, key=lambda c: -(sh[c] * w).sum())[:4]
        fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
        rows = []
        for a, c in zip(axes.ravel(), top):
            g = "gold_" + c
            m = sh.assign(p=sh[c] * w, g=sh[g] * w).groupby("month").agg(p=("p", "sum"), g=("g", "sum"), n=("n_reports", "sum"))
            a.plot(range(len(m)), (m["g"] / m["n"]).to_numpy(), label="human codes", linewidth=1.2)
            a.plot(range(len(m)), (m["p"] / m["n"]).to_numpy(), label="classifier", linewidth=1.2)
            a.set_title(c.removeprefix("cf_share_"), fontsize=9)
            rows.append({"label": c.removeprefix("cf_share_"), "gold share": f"{(sh[g] * w).sum() / w.sum():.3f}",
                         "classifier share": f"{(sh[c] * w).sum() / w.sum():.3f}"})
        ticks = list(range(0, len(m), 12))
        for a in axes[-1]:
            a.set_xticks(ticks, [m.index[i] for i in ticks], rotation=45, fontsize=8)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("Contributing-factor share of reports per month")
        fig.tight_layout()
        fig.savefig(FIG / "phase2_cf_share.png", dpi=130)
        plt.close(fig)
        md += [*md_table(pd.DataFrame(rows), index=False), "",
               "![category counts](figures/phase2_category_monthly.png)", "",
               "![cf shares](figures/phase2_cf_share.png)", ""]
    else:
        md += ["![category counts](figures/phase2_category_monthly.png)", ""]
    out = ROOT / "docs" / "results" / "phase2_trends.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out} and figures in {FIG}")


if __name__ == "__main__":
    main()
