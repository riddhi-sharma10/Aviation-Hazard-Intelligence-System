"""Load raw ASRS CSV exports into one clean table.

    python scripts/load_asrs.py                       # reads data/raw/asrs/*.csv (from the config)
    python scripts/load_asrs.py --raw-dir data/raw/synthetic --out data/interim/synthetic_clean.csv

Also writes value_counts.md next to the output: the distinct coded values that really occur in
the export. Use it in Week 1 to check and freeze configs/taxonomy_v1.yaml.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.asrs import loader  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=cfg["data"]["asrs_raw_dir"])
    ap.add_argument("--out", default=cfg["data"]["clean_path"])
    a = ap.parse_args()

    df, stats = loader.load_dir(resolve(a.raw_dir))
    out = resolve(a.out)
    loader.write_clean(df, out)
    vc = out.with_name(out.stem + "_value_counts.md")
    vc.write_text(loader.value_counts_report(df), encoding="utf-8")

    print(f"Files read:          {stats['files']}")
    print(f"Rows in:             {stats['rows_in']:,}")
    print(f"Duplicates dropped:  {stats['duplicates_dropped']:,}")
    print(f"Rows out:            {stats['rows_out']:,}")
    print(f"Month range:         {df.loc[df['month'] != '', 'month'].min()} to {df['month'].max()}")
    print(f"Clean table:         {out}")
    print(f"Value counts:        {vc}")
    for w in stats["warnings"]:
        print(f"WARNING: {w}")


if __name__ == "__main__":
    main()
