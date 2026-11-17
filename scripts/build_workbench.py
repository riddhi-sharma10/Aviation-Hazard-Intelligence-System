"""Build what the workbench needs once: the saved reader, the report store and the monthly series table.

    python scripts/build_workbench.py                  # everything that is missing
    python scripts/build_workbench.py --force          # rebuild all
    python scripts/build_workbench.py --only store     # one part: reader, store or series

Writes to data/processed/workbench/ (gitignored). Needs the shared files named in docs/DEMO.md: asrs_clean.csv, the
assistant index metadata (meta.csv) and the weather and traffic tables. Nothing here calls an LLM or the network (D-15).
The reader takes a few minutes to fit; the store and the series table take seconds.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from ahis.asrs import loader  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402
from ahis.workbench import monitor, reader_model, store  # noqa: E402

OUT = "data/processed/workbench"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="rebuild even if the file exists")
    ap.add_argument("--only", choices=["reader", "store", "series"], default=None)
    ap.add_argument("--limit", type=int, default=None, help="reader only: subsample the reports (smoke test, never for real use)")
    a = ap.parse_args()
    cfg = load_config()
    out = resolve(OUT)
    out.mkdir(parents=True, exist_ok=True)
    want = lambda part: a.only in (None, part)   # noqa: E731

    if want("store"):
        db = out / "reports.db"
        if db.exists() and not a.force:
            print(f"report store exists: {db}")
        else:
            t0 = time.time()
            clean = loader.read_clean(resolve(cfg["data"]["clean_path"]))
            meta = pd.read_csv(resolve(cfg["assistant"]["retrieval"]["index_dir"]) / "meta.csv", dtype={"acn": str})
            store.build_store(clean, meta, db)
            print(f"  {time.time() - t0:.0f}s")

    if want("series"):
        path = out / "series_monthly.csv"
        if path.exists() and not a.force:
            print(f"series table exists: {path}")
        else:
            t0 = time.time()
            table = monitor.build_series_table(cfg)
            table.to_csv(path, index=False)
            print(f"series table: {len(table):,} rows, {table[['region', 'category']].drop_duplicates().shape[0]} series -> {path} ({time.time() - t0:.0f}s)")

    if want("reader"):
        path = out / "reader.joblib"
        if path.exists() and not a.force:
            print(f"reader exists: {path}")
        else:
            model, info = reader_model.train_final_reader(cfg, limit=a.limit)
            reader_model.save_reader(model, info, path)
            print(f"reader saved: {path}")


if __name__ == "__main__":
    main()
