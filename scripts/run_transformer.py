"""Phase 1: fine-tune DistilBERT (free; use a GPU such as Colab) and predict the dev and eval sets.

    python3 scripts/run_transformer.py --name distilbert_512 --max-len 512 --epochs 4

Writes data/processed/reader/<set>/<name>.jsonl. Score with scripts/score_reader.py.
After every epoch the val set picks the best epoch and the thresholds; dev and eval are never used for tuning.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.asrs import loader, taxonomy  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402
from ahis.eval import splits  # noqa: E402
from ahis.reader import data, scoring  # noqa: E402
from ahis.reader.transformer import TransformerReader  # noqa: E402


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-size", type=int, default=100000, help="cap; default uses the whole train split")
    ap.add_argument("--val-size", type=int, default=100000, help="cap; default uses the whole val split")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--name", default="distilbert_512")
    a = ap.parse_args()

    seed = cfg["extraction"]["random_seed"]
    tax = taxonomy.load_taxonomy()
    df = loader.read_clean(resolve(cfg["data"]["clean_path"]))
    tr, va, _ = data.split_frames(df, cfg)
    sets = {name: data.frame_for(df, data.read_set(name, cfg)) for name in ("dev", "eval")}
    splits.assert_disjoint("acn", tr, sets["eval"])
    splits.assert_disjoint("acn", va, sets["eval"])
    tr = tr.sample(n=min(a.train_size, len(tr)), random_state=seed)
    va = va.sample(n=min(a.val_size, len(va)), random_state=seed)
    gold_tr = [data.gold_labels(r, tax) for _, r in tr.iterrows()]
    gold_va = [data.gold_labels(r, tax) for _, r in va.iterrows()]
    labels = {ax: taxonomy.axis_labels(ax, tax) for ax in data.AXES}
    print(f"train {len(tr):,}, val {len(va):,}, epochs {a.epochs}, max_len {a.max_len}", flush=True)

    t0 = time.time()
    model = TransformerReader(labels, max_len=a.max_len, seed=seed, name=a.name).fit(
        tr["narrative"].tolist(), gold_tr, va["narrative"].tolist(), gold_va, epochs=a.epochs,
        log=lambda m: print(m, flush=True))
    print(f"fit in {time.time() - t0:.0f}s, best epoch {model.best_epoch}, thresholds {model.threshold}", flush=True)
    out_dir = resolve(cfg["extraction"]["out_dir"])
    for set_name, frame in sets.items():
        preds = model.predict(frame["narrative"].tolist())
        scoring.write_predictions(out_dir / set_name / f"{model.name}.jsonl", model.name,
                                  frame["acn"].astype(str).tolist(), preds)
    print("Done. Next: python3 scripts/score_reader.py", flush=True)


if __name__ == "__main__":
    main()
