"""Phase 1 error analysis: dump a fixed random sample of a reader's mistakes on the DEV set.

    python3 scripts/error_sample.py --system tfidf_logreg --n 50

Writes docs/results/error_sample_<system>.md (narrative excerpt, gold, predicted, per axis).
Dev only: the eval set is never inspected for tuning.
"""
import argparse, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ahis.asrs import loader, taxonomy  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402
from ahis.reader import data, scoring  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--system", default="tfidf_logreg")
ap.add_argument("--n", type=int, default=50)
a = ap.parse_args()
cfg, tax = load_config(), taxonomy.load_taxonomy()
df = loader.read_clean(resolve(cfg["data"]["clean_path"]))
acns = data.read_set("dev", cfg)
frame = data.frame_for(df, acns)
_, pred = scoring.read_predictions(resolve(cfg["extraction"]["out_dir"]) / "dev" / f"{a.system}.jsonl")
rows = []
for _, r in frame.iterrows():
    g, p = data.gold_labels(r, tax), pred[str(r["acn"])]
    errs = {ax: (sorted(g[ax]), sorted(p[ax])) for ax in data.AXES if g[ax] != p[ax]}
    if errs:
        rows.append((str(r["acn"]), r["narrative"], errs))
random.Random(42).shuffle(rows)
out = [f"# Error sample: {a.system} on dev ({len(rows)} of {len(frame)} reports have at least one wrong axis; showing {a.n})\n"]
for acn, narr, errs in rows[:a.n]:
    out.append(f"## ACN {acn}\n\n> {narr[:700].strip()}{'...' if len(narr) > 700 else ''}\n")
    for ax, (g, p) in errs.items():
        out.append(f"- **{ax}** gold: {g} | predicted: {p}")
    out.append("")
path = ROOT / "docs/results" / f"error_sample_{a.system}.md"
path.write_text("\n".join(out), encoding="utf-8")
print(path, len(rows))
