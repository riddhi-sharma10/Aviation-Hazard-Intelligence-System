"""Retrieval check for the Phase 5 index: precision@k per label against the HUMAN ASRS codes (D-29).

  python scripts/retrieval_check.py            # needs the full index from scripts/build_index.py

Writes docs/results/phase5_retrieval.md. Real data only; never run this on the sample index for a reported number.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.assistant import index as idx  # noqa: E402
from ahis.assistant import retrieval_check as rc  # noqa: E402
from ahis.assistant.retrieval import ReportIndex  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index-dir", default=None)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="docs/results/phase5_retrieval.md")
    a = ap.parse_args()

    s = load_config()["assistant"]["retrieval"]
    index = ReportIndex.load(resolve(a.index_dir or s["index_dir"]))
    model = index.info["embedding_model"]
    encoder = idx.SentenceTransformerEncoder(model, s["batch_size"])

    table = rc.precision_at_k(index, encoder, k=a.k).sort_values("lift", ascending=False)
    summ = rc.summarise(table)

    lines = [
        "# Phase 5 retrieval check",
        "",
        f"Index: {len(index):,} reports, model `{model}`, exact cosine search. Query = the label's own name; a hit is right when the label",
        f"is in the report's **human** ASRS codes. Precision is over the top {a.k} reports. Prevalence is the label's share of all reports,",
        "which is what random retrieval would score. Intervals are bootstrap intervals over the retrieved reports, so they are wide.",
        "Label names are crude queries (a label like \"Human Factors\" says nothing); this checks the search, not the assistant.",
        "",
        f"**Macro over {summ['n_labels']} labels:** precision@{a.k} {summ['macro_precision']:.3f} "
        f"[{summ['lo']:.3f}, {summ['hi']:.3f}] against a mean prevalence of {summ['macro_prevalence']:.3f}; "
        f"{summ['labels_above_prevalence']} of {summ['n_labels']} labels score above their own prevalence.",
        "",
        f"| axis | label | reports with label | prevalence | precision@{a.k} [95% CI] | lift |",
        "|---|---|---|---|---|---|",
    ]
    for r in table.itertuples():
        lines.append(f"| {r.axis} | {r.label} | {r.n_reports:,} | {r.prevalence:.3f} | "
                     f"{r.precision_at_k:.2f} [{r.lo:.2f}, {r.hi:.2f}] | {r.lift:.1f}x |")
    out = resolve(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(f"macro precision@{a.k} {summ['macro_precision']:.3f} [{summ['lo']:.3f}, {summ['hi']:.3f}] "
          f"vs prevalence {summ['macro_prevalence']:.3f}; {summ['labels_above_prevalence']}/{summ['n_labels']} above prevalence")


if __name__ == "__main__":
    main()
