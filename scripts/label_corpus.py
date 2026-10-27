"""Phase 2 (P1): label every ASRS report with the TF-IDF reader, out-of-fold, and build the trend tables.

    python scripts/label_corpus.py                       # full run, writes data/processed/labels/
    python scripts/label_corpus.py --limit 4000 --out-dir /tmp/labels_smoke   # quick smoke test

Writes (see docs/PHASE2_3_PLAN.md):
    labels_long.csv          acn, month, region, split, axis, label, prob, predicted   (prob >= 0.05 or predicted)
    region_month_shares.csv  region, month, n_reports, cf_share_*, hf_share_*  (mean predicted probability)
                             and gold_cf_share_*, gold_hf_share_* (same shares from the human ASRS codes)
and docs/results/phase2_labelling_check.md (out-of-fold F1 vs gold, compared with the Phase 1 eval table).

Train-period reports are labelled by models that never saw them (month-block cross-fitting); val and test
reports by a model fitted on all of train. Input is the narrative only. Never run on synthetic data for results.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.asrs import loader, taxonomy  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402
from ahis.data import airports  # noqa: E402
from ahis.eval import metrics  # noqa: E402
from ahis.reader import baselines, data, labelling  # noqa: E402


def region_of(row_airport: str, resolved: bool) -> str:
    """Same pooling as the Phase 0 sparsity series: unresolved airports are 'Other'."""
    return airports.faa_region(row_airport) if resolved else "Other"


def f1_row(gold: list[set[str]], pred: list[set[str]], labels: list[str]) -> tuple[float, float]:
    r = metrics.multilabel_prf(gold, pred, labels=labels)
    return r["micro"]["f1"], r["macro_supported"]["f1"]


def md_table(t: pd.DataFrame) -> list[str]:
    return ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)] +            ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    lc = cfg["labelling"]
    ap.add_argument("--n-folds", type=int, default=lc["n_folds"])
    ap.add_argument("--min-prob", type=float, default=lc["min_prob"], help="drop long-file rows below this (unless predicted)")
    ap.add_argument("--limit", type=int, default=None, help="random subsample of reports, for smoke tests only")
    ap.add_argument("--out-dir", default=lc["out_dir"])
    ap.add_argument("--report", default="docs/results/phase2_labelling_check.md")
    a = ap.parse_args()

    tax = taxonomy.load_taxonomy()
    labels = {ax: taxonomy.axis_labels(ax, tax) for ax in data.AXES}
    df = data.usable(loader.read_clean(resolve(cfg["data"]["clean_path"]))).reset_index(drop=True)
    if a.limit:
        df = df.sample(n=min(a.limit, len(df)), random_state=cfg["extraction"]["random_seed"]).reset_index(drop=True)
    m, s = df["month"].astype(str), cfg["splits"]
    df["split"] = np.where(m <= s["train_end"], "train", np.where(m <= s["val_end"], "val", "test"))
    df["region"] = [region_of(ap_, r) for ap_, r in zip(df["airport"], df["airport_resolved"])]
    df["gold"] = [data.gold_labels(r, tax) for _, r in df.iterrows()]
    print(f"{len(df):,} reports: " + ", ".join(f"{k} {v:,}" for k, v in df["split"].value_counts().items()))

    val = df[df["split"] == "val"]
    seed = cfg["extraction"]["random_seed"]

    def fit_fn(part: pd.DataFrame):
        t0 = time.time()
        model = baselines.TfidfBaseline(seed=seed).fit(
            part["narrative"].tolist(), part["gold"].tolist(), val["narrative"].tolist(), val["gold"].tolist(), labels)
        print(f"  fitted on {len(part):,} reports in {time.time() - t0:.0f}s")
        return model

    scores, fold = labelling.cross_fit_scores(df, fit_fn, labels, n_folds=a.n_folds)

    # ---- output tables
    out = resolve(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = df[["acn", "month", "region", "split"]].assign(acn=df["acn"].astype(str))
    labelling.to_long(meta, scores, labels, a.min_prob).to_csv(out / "labels_long.csv", index=False)

    lo, hi = cfg["data"]["date_range"]["start"], cfg["data"]["date_range"]["end"]
    keep = ((df["month"] >= lo) & (df["month"] <= hi) & df["airport_resolved"] & (df["region"] != "Other")).to_numpy()
    pred_cols = labelling.share_columns({ax: scores[ax][0] for ax in labelling.SHARE_AXES}, labels)
    gold_cols = labelling.share_columns(
        {ax: labelling.gold_matrix([g[ax] for g in df["gold"]], labels[ax]) for ax in labelling.SHARE_AXES},
        labels, prefix="gold_")
    shares = labelling.region_month_shares(meta[keep], pred_cols[keep], gold_cols[keep])
    shares.to_csv(out / "region_month_shares.csv", index=False)
    print(f"wrote {out}/labels_long.csv and region_month_shares.csv ({len(shares):,} region-months)")

    # ---- the leakage check: out-of-fold F1 on train should look like the held-out F1, not like in-sample
    raw = fit_fn(df[df["split"] == "train"]).score(df.loc[df["split"] == "train", "narrative"].tolist())
    in_train = (df["split"] == "train").to_numpy()
    insample = {}
    for ax in data.AXES:                   # back onto the full label list, with the train rows in place
        P, Y = labelling.to_full(*raw[ax], labels[ax])
        Pf, Yf = np.zeros((len(df), P.shape[1])), np.zeros((len(df), P.shape[1]), dtype=bool)
        Pf[in_train], Yf[in_train] = P, Y
        insample[ax] = (Pf, Yf)
    eval_acns = set(data.read_set("eval", cfg)) if (data.sets_dir(cfg) / "eval_acns.txt").exists() else set()
    parts = {
        "train, out-of-fold (what the predictor sees)": (df["split"] == "train", scores),
        "train, in-sample (what we avoided)": (df["split"] == "train", insample),
        "val (thresholds tuned here, slightly optimistic)": (df["split"] == "val", scores),
        "test, all 2024+ reports": (df["split"] == "test", scores),
    }
    if eval_acns:
        parts["test, the 500-report eval set"] = (df["acn"].astype(str).isin(eval_acns), scores)

    rows = []
    for name, (mask, sc) in parts.items():
        mask = mask.to_numpy()
        row = {"slice": name, "n": int(mask.sum())}
        for ax in data.AXES:
            Y = sc[ax][1]
            micro, macro = f1_row([g[ax] for g in df["gold"][mask]], labelling.decode(Y[mask], labels[ax]), labels[ax])
            row[ax] = f"{micro:.3f} / {macro:.3f}"
        rows.append(row)
    table = pd.DataFrame(rows)

    # reference: Phase 1 eval table, tfidf_logreg micro F1 per axis
    ref = {"anomaly": 0.760, "contributing_factor": 0.685, "primary_problem": 0.692, "human_factor": 0.530}
    md = ["# Phase 2 labelling check (TF-IDF, out-of-fold)", "",
          f"{len(df):,} reports labelled. Cells are **micro F1 / macro F1** (macro over labels with gold support) against "
          "the human ASRS codes. Train reports are labelled by a model that never saw their month block "
          f"({a.n_folds} contiguous month blocks); val and test by a model fitted on all of train.", "",
          *md_table(table), "",
          "Phase 1 reference (500-report eval set, micro F1): "
          + ", ".join(f"{k} {v:.3f}" for k, v in ref.items()) + " (docs/results/phase1_f1_table.md).", "",
          "How to read it: the out-of-fold train row should sit close to the held-out rows. The in-sample row shows the "
          "inflation we avoided; if the out-of-fold row were as high as the in-sample row, something would be leaking."]
    rep = resolve(a.report)
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(table.to_string(index=False))
    print(f"wrote {rep}")


if __name__ == "__main__":
    main()
