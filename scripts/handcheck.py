"""Phase F: blind hand-check of the assistant's citations on the DEV run (D-31).

    py scripts/eval_assistant.py --split dev        # first: the frozen dev run (writes eval_dev.jsonl)
    py scripts/handcheck.py sample                  # draws about 30 citations and writes the files below
    py scripts/handcheck.py fill                    # read each narrative in the terminal and answer y / n / u (saves as you go, q to stop and resume)
    py scripts/handcheck.py score                   # compares your verdicts with the checker's, writes docs/results/phase5_handcheck.md
    py scripts/handcheck.py annotate                # after scoring: say which side was wrong for each disagreement, then run `score` again

`sample` writes to data/processed/assistant/handcheck/ (gitignored, it contains narratives): blind.md (narrative and claim only, to read in an editor),
verdicts.csv (to fill in by hand or with `fill`) and key.json (the checker's verdicts: do not open it before you have finished). It refuses to overwrite
a verdicts.csv that already has answers unless --force. The dev run only: the test questions are never used here.
--out-dir and --results-dir redirect the files (used to rehearse the whole flow without touching the real ones).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.assistant import evaluation as ev, forecast_evidence, handcheck as hc, verify  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402


def _filled(path: Path) -> bool:
    if not path.exists():
        return False
    with path.open(encoding="utf-8", newline="") as f:
        return any((r.get("verdict") or "").strip() for r in csv.DictReader(f))


def main() -> None:
    cfg = load_config()
    ecfg = cfg["assistant"]["evaluation"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["sample", "fill", "score", "annotate"])
    ap.add_argument("--seed", type=int, default=ecfg["seed"])
    ap.add_argument("--n-reports", type=int, default=14)
    ap.add_argument("--n-graph", type=int, default=10)
    ap.add_argument("--n-controls", type=int, default=6)
    ap.add_argument("--n-boot", type=int, default=ecfg["n_boot"])
    ap.add_argument("--force", action="store_true", help="overwrite a verdicts.csv that already has answers")
    ap.add_argument("--out-dir", default=ecfg["out_dir"], help="folder holding eval_dev.jsonl and the handcheck folder")
    ap.add_argument("--results-dir", default=ecfg["results_dir"], help="where phase5_handcheck.md is written")
    a = ap.parse_args()

    out = resolve(a.out_dir)
    folder = out / "handcheck"
    results_path = out / "eval_dev.jsonl"

    if a.action == "sample":
        if not results_path.exists():
            sys.exit(f"{results_path} not found: run `py scripts/eval_assistant.py --split dev` first.")
        if _filled(folder / "verdicts.csv") and not a.force:
            sys.exit(f"{folder / 'verdicts.csv'} already has answers; pass --force to overwrite it (your answers would be lost).")
        results = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        corpus = verify.Corpus.from_clean(keep_narratives=True)
        from ahis.assistant import retrieval
        dev = ev.load_questions(resolve(ecfg["questions_dir"]) / "dev.yaml")
        controls = hc.controls_from_search(dev, retrieval.search, corpus)
        try:
            items = hc.build_sample(results, a.seed, a.n_reports, a.n_graph, controls, a.n_controls)
        except ValueError as e:
            sys.exit(str(e))
        folder.mkdir(parents=True, exist_ok=True)
        hc.write_blind_sheet(items, corpus, folder / "blind.md")
        hc.write_template(items, folder / "verdicts.csv")
        hc.write_key(items, folder / "key.json", {"seed": a.seed, "n_reports": a.n_reports, "n_graph": a.n_graph, "n_controls": a.n_controls,
                                                  "controls_available": len(controls)})
        kinds = {k: sum(i.kind == k for i in items) for k in ("report", "graph_edge", "control")}
        print(f"{len(items)} items ({kinds}), {sum(len(i.claims) for i in items)} claims; {len(controls)} control candidates")
        print(f"read {folder / 'blind.md'} and fill in {folder / 'verdicts.csv'} (y / n / u), or run `py scripts/handcheck.py fill`. Do not open key.json until you are done.")
        return

    if not (folder / "key.json").exists():
        sys.exit(f"{folder / 'key.json'} not found: run `py scripts/handcheck.py sample` first.")
    items, params = hc.read_key(folder / "key.json")

    if a.action == "fill":
        corpus = verify.Corpus.from_clean(keep_narratives=True)
        finished = hc.interactive_fill(items, corpus, folder / "verdicts.csv")
        print("\nall claims answered: run `py scripts/handcheck.py score`." if finished else "\nsaved. Run `py scripts/handcheck.py fill` again to continue.")
        return

    try:
        judg = hc.read_verdicts(folder / "verdicts.csv", items)
    except ValueError as e:
        sys.exit(str(e))

    if a.action == "annotate":
        corpus = verify.Corpus.from_clean(keep_narratives=True)
        total = hc.write_annotation_packets(items, judg, corpus, folder / "annotate_packets.md")
        print(f"{total} disagreements; all of them with the codes and the full narrative are also in {folder / 'annotate_packets.md'}")
        n = hc.interactive_annotate(items, judg, folder / "verdicts.csv", corpus=corpus)
        after = hc.read_verdicts(folder / "verdicts.csv", items)
        left = sum(1 for it, i, x, y in hc._pairs(items, after) if x != y and not after[(it.item_id, i)]["side_wrong"])
        print(f"\n{n} annotated in this session, {left} still without an answer. Run `py scripts/handcheck.py score` again to put them in the result.")
        return

    if not results_path.exists():
        sys.exit(f"{results_path} not found: needed for the forecast text check; run `py scripts/eval_assistant.py --split dev`.")
    results = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    s = hc.score(items, judg, a.n_boot, a.seed)
    checks = hc.forecast_text_checks(results, forecast_evidence.default_table())
    md = resolve(a.results_dir) / "phase5_handcheck.md"
    previous = md.read_text(encoding="utf-8") if md.exists() else None
    md.write_text(hc.keep_manual_section(hc.to_markdown(s, checks, params), previous), encoding="utf-8")
    ag = s["agreement"]
    print(f"agreement {ag['k']} of {s['n_claims']} = {ag['rate']:.2f}; kappa "
          + (f"{s['kappa']['value']:.2f}" if s["kappa"]["value"] is not None else "n/a")
          + f"; disagreements {len(s['disagreements'])}; forecast text checks ok {sum(c['ok'] for c in checks)} of {len(checks)}")
    print(f"wrote {md}")


if __name__ == "__main__":
    main()
