"""Phase 4: train the explicit small Transformer (reader/mini_transformer.py) from scratch and predict the dev and eval sets.

    python3 scripts/run_mini_transformer.py --name mini_transformer_small --d-model 128 --layers 2 --heads 4 --ff 512

Writes data/processed/reader/<set>/<name>.jsonl; score with scripts/score_reader.py. After every epoch the val set picks the best epoch and the
thresholds; dev and eval are never used for tuning. Use a GPU (Colab T4): about 10 minutes for the small model.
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
from ahis.reader.mini_transformer import MiniTransformerReader  # noqa: E402


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="mini_transformer_small")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--vocab", type=int, default=30000)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train-size", type=int, default=100000, help="cap; default uses the whole train split")
    a = ap.parse_args()

    seed = cfg["extraction"]["random_seed"]
    tax = taxonomy.load_taxonomy()
    df = loader.read_clean(resolve(cfg["data"]["clean_path"]))
    if df["narrative"].str.startswith("SYNTHETIC REPORT").any():
        sys.exit("Synthetic data: never report numbers from it.")
    tr, va, _ = data.split_frames(df, cfg)
    sets = {name: data.frame_for(df, data.read_set(name, cfg)) for name in ("dev", "eval")}
    splits.assert_disjoint("acn", tr, sets["eval"])
    splits.assert_disjoint("acn", va, sets["eval"])
    tr = tr.sample(n=min(a.train_size, len(tr)), random_state=seed)
    gold_tr = [data.gold_labels(r, tax) for _, r in tr.iterrows()]
    gold_va = [data.gold_labels(r, tax) for _, r in va.iterrows()]
    labels = {ax: taxonomy.axis_labels(ax, tax) for ax in data.AXES}
    print(f"{a.name}: train {len(tr):,}, val {len(va):,}, d_model {a.d_model}, layers {a.layers}, heads {a.heads}, ff {a.ff}, "
          f"max_len {a.max_len}, epochs {a.epochs}, lr {a.lr}", flush=True)

    t0 = time.time()
    model = MiniTransformerReader(labels, max_len=a.max_len, seed=seed, name=a.name, vocab_size=a.vocab, d_model=a.d_model,
                                  n_layers=a.layers, n_heads=a.heads, d_ff=a.ff, dropout=a.dropout)
    model.fit(tr["narrative"].tolist(), gold_tr, va["narrative"].tolist(), gold_va, epochs=a.epochs, batch=a.batch, lr=a.lr,
              log=lambda m: print(m, flush=True))
    print(f"fit in {time.time() - t0:.0f}s, best epoch {model.best_epoch}, val mean micro F1 {model.best_val:.4f}, thresholds {model.threshold}",
          flush=True)
    out_dir = resolve(cfg["extraction"]["out_dir"])
    for set_name, frame in sets.items():
        preds = model.predict(frame["narrative"].tolist())
        scoring.write_predictions(out_dir / set_name / f"{model.name}.jsonl", model.name, frame["acn"].astype(str).tolist(), preds)
    print("Done. Next: python3 scripts/score_reader.py", flush=True)


if __name__ == "__main__":
    main()
