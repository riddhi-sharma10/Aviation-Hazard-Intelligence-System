"""Build the embedding index the Phase 5 assistant searches (decision D-29).

  python scripts/build_index.py                       # all usable reports; resumable, safe to re-run
  python scripts/build_index.py --limit 500 --out-dir data/processed/assistant_sample   # quick dry run

Needs data/interim/asrs_clean.csv and data/processed/labels/labels_long.csv. The model is free and local; its
weights download once from Hugging Face. Only the narrative is embedded (never the synopsis or the ACN).
The output folder is gitignored: share it over Drive, never commit it.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.asrs import loader  # noqa: E402
from ahis.assistant import index as idx  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402
from ahis.reader import data as reader_data  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", default=None, help="clean ASRS table (default: data.clean_path from the config)")
    ap.add_argument("--out-dir", default=None, help="index folder (default: assistant.retrieval.index_dir)")
    ap.add_argument("--model", default=None, help="embedding model (default: assistant.retrieval.embedding_model)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N usable reports (dry run; needs --out-dir)")
    a = ap.parse_args()
    if a.limit and not a.out_dir:
        ap.error("--limit needs --out-dir, so a sample can never overwrite the real index")

    cfg = load_config()
    s = cfg["assistant"]["retrieval"]
    model = a.model or s["embedding_model"]
    out_dir = resolve(a.out_dir or s["index_dir"])

    t0 = time.time()
    clean = reader_data.usable(loader.read_clean(resolve(a.clean or cfg["data"]["clean_path"])))
    if a.limit:
        clean = clean.head(a.limit)
    print(f"{len(clean):,} usable reports (narrative and month present)")

    labels = pd.read_csv(resolve(s["labels_path"]), usecols=["acn", "axis", "label", "predicted"], dtype={"acn": str})
    meta = idx.build_meta(clean, idx.predicted_by_acn(labels), cfg, snippet_chars=s["snippet_chars"])
    print(f"metadata built in {time.time() - t0:.0f}s")

    encoder = idx.SentenceTransformerEncoder(model, s["batch_size"])
    t1 = time.time()
    emb = idx.build_embeddings(clean["narrative"].tolist(), encoder, model, out_dir, s["shard_size"])
    idx.save_index(out_dir, emb, meta, model)
    print(f"embedded {emb.shape[0]:,} reports ({emb.shape[1]} dims) in {time.time() - t1:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
