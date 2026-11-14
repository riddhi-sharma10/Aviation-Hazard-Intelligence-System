"""Phase 5: score the assistant on a question set (D-31).

    py scripts/eval_assistant.py --split dev              # free to run any time; the dev questions are for tuning
    py scripts/eval_assistant.py --split test --final     # ONCE, after Manya's thresholds and Mehak's rules are frozen

Calls compose.answer on every question, checks every citation the user is shown against the human ASRS codes (verify.py), tests the wording rules
and writes per-question results (data/processed/assistant/eval_<split>.jsonl, gitignored) and a summary (docs/results/phase5_assistant_<split>.md).
Add --similarity to also record the narrative-similarity signal (slower, informational only).

The test split needs --final. Order of a final run: load everything, run one answerable DEV question of each type as a preflight (so a missing
index, graph or predictions file is found while the run can still be repeated), THEN record the commit hash, the date and the assistant settings in
data/processed/assistant/test_run.json, THEN score. It refuses to run if that file exists, if test.yaml no longer matches FROZEN.txt, or if the
working tree is dirty (commit first). A crash after the lock marks it `failed`; only a written reason in D-31 lets the lock be deleted.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.assistant import compose, evaluation as ev, forecast_evidence, verify  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402


def main() -> None:
    cfg = load_config()
    ecfg = cfg["assistant"]["evaluation"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--final", action="store_true", help="required for the test split; scores it once and locks it")
    ap.add_argument("--similarity", action="store_true", help="also record the narrative-similarity signal (informational)")
    ap.add_argument("--n-boot", type=int, default=ecfg["n_boot"])
    a = ap.parse_args()

    if a.split == "test" and not a.final:
        sys.exit("The test questions are scored once: pass --final (after the thresholds and rules are frozen).")
    if a.split == "dev" and a.final:
        sys.exit("--final is only for the test split.")

    qdir = resolve(ecfg["questions_dir"])
    out_dir = resolve(ecfg["out_dir"])
    lock = out_dir / "test_run.json"
    questions = ev.load_questions(qdir / f"{a.split}.yaml")
    dev_questions = ev.load_questions(qdir / "dev.yaml")
    print(f"{len(questions)} {a.split} questions; loading the human codes and the forecast table ...")
    corpus = verify.Corpus.from_clean(keep_narratives=a.similarity)
    sim = None
    if a.similarity:
        train_end = cfg["splits"]["train_end"]
        sim = verify.Similarity(corpus, [x for x in corpus.acns() if corpus.month(x) <= train_end])
    table = forecast_evidence.default_table()

    try:
        results, info = ev.run_split(
            questions, compose.answer, corpus, table, sim, final=a.final, dev_questions=dev_questions, lock_path=lock, root=ROOT,
            questions_dir=qdir, settings=cfg["assistant"],
            progress=lambda r: print(f"  {r['id']:4s} {r['type']:8s} expected {r['expected']:6s} -> {r['outcome']}"))
    except ev.FinalRunBlocked as e:
        sys.exit(f"BLOCKED: {e}")
    except RuntimeError as e:
        if str(e).startswith("preflight failed"):
            sys.exit(f"{e}\nFix it and run again; nothing was locked.")
        raise
    if info is not None:
        print(f"final run done at commit {info['commit'][:10]}")

    try:
        summary = ev.summarize(results, a.n_boot, ecfg["seed"])
        out_dir.mkdir(parents=True, exist_ok=True)
        jsonl = out_dir / f"eval_{a.split}.jsonl"
        with jsonl.open("w", encoding="utf-8") as f:                       # the raw results first, so a later failure cannot lose them
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        commit, dirty = ev.git_state(ROOT)
        meta = {"split": a.split, "date": datetime.now().strftime("%Y-%m-%d"), "commit": commit[:10], "dirty": dirty,
                "n_boot": a.n_boot, "seed": ecfg["seed"]}
        md = resolve(ecfg["results_dir"]) / f"phase5_assistant_{a.split}.md"
        md.write_text(ev.to_markdown(summary, results, meta), encoding="utf-8")
    except BaseException as e:
        if info is not None:
            ev.fail_final_run(lock, info, f"scoring finished but writing the report failed ({type(e).__name__}: {e}); the raw results are in "
                                          f"{out_dir / 'eval_test.jsonl'}")
        raise

    d = summary["decision_accuracy"]
    c = summary["citations"]["all"]["precision"]
    print(f"decision accuracy {d['k']} of {d['n']}; citation precision "
          + (f"{c['rate']:.2f} [{c['lo']:.2f}, {c['hi']:.2f}]" if c else "n/a") + f"; wrong refusals {len(summary['answerable']['wrongly_refused'])}, "
          f"wrong answers {len(summary['unanswerable']['wrongly_answered'])}, errors {len(summary['errors'])}, "
          f"checker errors {len(summary['check_errors'])}")
    print(f"wrote {jsonl} and {md}")
    if info is not None:
        ev.finish_final_run(lock, info, {"decision_correct": d["k"], "n": d["n"]})


if __name__ == "__main__":
    main()
