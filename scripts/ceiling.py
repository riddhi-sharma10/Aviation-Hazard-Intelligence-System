"""Phase 1 optional: human ceiling estimate. Two people hand-label the same 50 dev reports.

    python3 scripts/ceiling.py make                      # writes docs/ceiling/sheet.csv (no gold labels shown)
    python3 scripts/ceiling.py score annotator_a.csv annotator_b.csv   # F1 of each vs ASRS gold + A vs B

Annotators fill the four label columns of a copy of sheet.csv with labels separated by ';' (exact names from
docs/ceiling/label_list.md). Report the result as the rough ceiling a model can expect against ASRS codes.
"""
import csv, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ahis.asrs import loader, taxonomy  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402
from ahis.eval import metrics  # noqa: E402
from ahis.reader import data  # noqa: E402

OUT = ROOT / "docs" / "ceiling"
cfg, tax = load_config(), taxonomy.load_taxonomy()
df = loader.read_clean(resolve(cfg["data"]["clean_path"]))
frame = data.frame_for(df, data.read_set("dev", cfg))


def make(n=50):
    OUT.mkdir(exist_ok=True)
    rows = frame.sample(n=n, random_state=7)
    with open(OUT / "sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["acn", "narrative", *data.AXES])
        for _, r in rows.iterrows():
            w.writerow([r["acn"], r["narrative"], "", "", "", ""])
    lines = ["# Label lists (use these exact names, separate several with ';')\n"]
    for ax in data.AXES:
        note = " (exactly ONE label)" if ax == "primary_problem" else " (leave empty if none applies)" if ax == "human_factor" else ""
        lines.append(f"## {ax}{note}\n" + "\n".join(f"- {l}" for l in taxonomy.axis_labels(ax, tax)) + "\n")
    (OUT / "label_list.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT/'sheet.csv'} and label_list.md. Give each annotator their own copy; do not compare notes.")


def read(path):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        out[r["acn"]] = {ax: {x.strip() for x in r[ax].split(";") if x.strip()} for ax in data.AXES}
    return out


def score(pa, pb):
    a, b = read(pa), read(pb)
    gold = {str(r["acn"]): data.gold_labels(r, tax) for _, r in frame.iterrows()}
    acns = [k for k in a if k in b and k in gold]
    print(f"{len(acns)} reports labelled by both")
    for ax in data.AXES:
        g = [gold[k][ax] for k in acns]
        f = lambda x, y: metrics.multilabel_prf(x, y)["micro"]["f1"]
        print(f"{ax:22s} A vs ASRS {f(g,[a[k][ax] for k in acns]):.3f} | B vs ASRS {f(g,[b[k][ax] for k in acns]):.3f}"
              f" | A vs B {f([a[k][ax] for k in acns],[b[k][ax] for k in acns]):.3f}")


if __name__ == "__main__":
    make() if sys.argv[1] == "make" else score(sys.argv[2], sys.argv[3])
