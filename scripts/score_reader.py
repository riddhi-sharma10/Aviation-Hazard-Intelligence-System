"""Phase 1: score every system's predictions on a locked set and write the F1 table.

    python scripts/score_reader.py                          # all *.jsonl in data/processed/reader/eval/
    python scripts/score_reader.py --set dev
    python scripts/score_reader.py --compare tfidf_logreg keyword_rules   # paired bootstrap A - B

Writes data/processed/reader/<set>_f1_table.md. Prediction files use the format documented in
src/ahis/reader/scoring.py; LLM extraction records are converted by scripts/run_extraction.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.asrs import loader, taxonomy  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402
from ahis.reader import data, scoring  # noqa: E402


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="eval", choices=["dev", "eval"])
    ap.add_argument("--compare", nargs=2, action="append", default=[], metavar=("A", "B"))
    ap.add_argument("--per-class", default="tfidf_logreg", help="system to print per-class tables for")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()

    tax = taxonomy.load_taxonomy()
    df = loader.read_clean(resolve(cfg["data"]["clean_path"]))
    acns = data.read_set(a.set, cfg)
    frame = data.frame_for(df, acns)
    gold = {str(r["acn"]): data.gold_labels(r, tax) for _, r in frame.iterrows()}

    pred_dir = resolve(cfg["extraction"]["out_dir"]) / a.set
    files = sorted(pred_dir.glob("*.jsonl"))
    if not files:
        sys.exit(f"No prediction files in {pred_dir}. Run scripts/run_baselines.py first.")
    preds = dict(scoring.read_predictions(f) for f in files)
    results = {name: scoring.score_system(gold, p, acns, tax, n_boot=a.n_boot) for name, p in preds.items()}

    L = [f"# Phase 1 F1 table - {a.set} set ({len(acns)} reports)", "",
         "Gold = ASRS analyst codes, canonicalised to taxonomy v1. 95% CIs from 1000 bootstrap resamples of "
         "reports. Macro F1 averages over labels with gold support. primary_problem is single-label, so its "
         "micro F1 equals accuracy. human_factor_coded = only reports where ASRS coded a human factor.", ""]
    missing = {n: r["n_missing_predictions"] for n, r in results.items() if r["n_missing_predictions"]}
    if missing:
        L += [f"Reports with no prediction (scored as empty): {missing}", ""]
    L.append(scoring.markdown_table(results))

    for sa, sb in a.compare:
        diff = scoring.compare(gold, preds[sa], preds[sb], acns, tax, n_boot=a.n_boot)
        L += [f"## Paired bootstrap: {sa} - {sb}", "", "| axis | micro diff [95% CI] | p | macro diff [95% CI] | p |",
              "|---|---|---|---|---|"]
        for ax, d in diff.items():
            mi, ma = d["micro"], d["macro"]
            L.append(f"| {ax} | {mi['mean_diff']:+.3f} [{mi['lo']:+.3f}, {mi['hi']:+.3f}] | {mi['p_two_sided']:.3f} | "
                     f"{ma['mean_diff']:+.3f} [{ma['lo']:+.3f}, {ma['hi']:+.3f}] | {ma['p_two_sided']:.3f} |")
        L.append("")

    if a.per_class in results:
        L += [f"## Per-class: {a.per_class}", ""]
        for ax in data.AXES:
            L += [f"### {ax}", "", scoring.per_class_table(results[a.per_class], ax), ""]

    out = resolve(cfg["extraction"]["out_dir"]) / f"{a.set}_f1_table.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:4]))
    print(scoring.markdown_table(results))
    print(f"Full table (with per-class and comparisons): {out}")


if __name__ == "__main__":
    main()
