"""Phase 1 / D-10: draw and LOCK the dev and eval report sets. Run once.

    python scripts/make_eval_sets.py

Writes configs/eval_sets/dev_acns.txt (200 reports from the 2023 val split, for prompt
iteration) and configs/eval_sets/eval_acns.txt (500 reports from the 2024-01..2026-05 test split,
scored once prompts are frozen). Both are committed so every teammate uses the same reports.
Refuses to overwrite existing sets; --overwrite needs a docs/decisions.md entry saying why.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.asrs import loader  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402
from ahis.reader import data  # noqa: E402


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    df = loader.read_clean(resolve(cfg["data"]["clean_path"]))
    if df["narrative"].str.startswith("SYNTHETIC REPORT").any():
        sys.exit("This is synthetic data - eval sets must be drawn from the real clean table.")
    tr, va, te = data.split_frames(df, cfg)
    sets = data.sample_sets(df, cfg)
    data.write_sets(sets, cfg, overwrite=a.overwrite)

    print(f"Split sizes: train {len(tr):,} (<= {cfg['splits']['train_end']}), val {len(va):,}, "
          f"test {len(te):,} (to {cfg['data']['date_range']['end']})")
    for name, acns in sets.items():
        months = data.frame_for(df, acns)["month"]
        years = Counter(m[:4] for m in months)
        print(f"{name}: {len(acns)} reports, {months.min()}..{months.max()}, by year {dict(sorted(years.items()))}")
    print(f"Written to {data.sets_dir(cfg)}. Commit these files; never tune on eval_acns.txt.")


if __name__ == "__main__":
    main()
