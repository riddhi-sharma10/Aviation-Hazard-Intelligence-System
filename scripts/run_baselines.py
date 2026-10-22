"""Phase 1: fit the non-LLM baselines on the train split and predict the dev and eval sets.

    python scripts/run_baselines.py

Writes data/processed/reader/<set>/<system>.jsonl for set in {dev, eval}. Score them with
scripts/score_reader.py. TF-IDF thresholds are tuned on the whole val split, never on eval.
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
from ahis.reader import baselines, data, scoring  # noqa: E402


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None, help="subset of: prevalence keyword_rules tfidf_logreg")
    a = ap.parse_args()

    tax = taxonomy.load_taxonomy()
    df = loader.read_clean(resolve(cfg["data"]["clean_path"]))
    tr, va, _ = data.split_frames(df, cfg)
    sets = {name: data.frame_for(df, data.read_set(name, cfg)) for name in ("dev", "eval")}
    splits.assert_disjoint("acn", tr, sets["eval"])
    splits.assert_disjoint("acn", va, sets["eval"])

    gold_tr = [data.gold_labels(r, tax) for _, r in tr.iterrows()]
    gold_va = [data.gold_labels(r, tax) for _, r in va.iterrows()]
    labels = {ax: taxonomy.axis_labels(ax, tax) for ax in data.AXES}
    print(f"train {len(tr):,} reports, val {len(va):,} reports")

    systems = {
        "prevalence": lambda: baselines.PrevalenceBaseline().fit(gold_tr),
        "keyword_rules": lambda: baselines.KeywordBaseline().fit(gold_tr),
        "tfidf_logreg": lambda: baselines.TfidfBaseline(seed=cfg["extraction"]["random_seed"]).fit(
            tr["narrative"].tolist(), gold_tr, va["narrative"].tolist(), gold_va, labels),
    }
    out_dir = resolve(cfg["extraction"]["out_dir"])
    for name, build in systems.items():
        if a.only and name not in a.only:
            continue
        t0 = time.time()
        model = build()
        extra = f", thresholds {model.threshold}" if hasattr(model, "threshold") else ""
        print(f"{name}: fit in {time.time() - t0:.0f}s{extra}")
        for set_name, frame in sets.items():
            preds = model.predict(frame["narrative"].tolist())
            scoring.write_predictions(out_dir / set_name / f"{name}.jsonl", name, frame["acn"].astype(str).tolist(), preds)
    print(f"Predictions written under {out_dir}/{{dev,eval}}/. Next: python scripts/score_reader.py")


if __name__ == "__main__":
    main()
