"""The end-to-end demo (Phase 7, D-36): report -> labels -> graph -> forecast -> assistant -> citation check -> the negative result.

    python scripts/demo.py                       # step by step, press Enter between steps
    python scripts/demo.py --auto                # no pauses (for a recording)
    python scripts/demo.py --auto --save docs/demo/transcript.txt
    python scripts/demo.py --only graph,forecast
    python scripts/demo.py --list

Real data and pre-built artifacts only. No LLM, no network, no cost: the embedding model is read from the local cache (HF_HUB_OFFLINE=1).
If an artifact is missing the demo says which one and the command that builds it, then stops.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")             # offline: the MiniLM weights must already be in the local cache (docs/DEMO.md)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.demo import flow  # noqa: E402

BANNER = ("AHIS demo. Real NASA ASRS data. No LLM, no paid service. Associations only, never causes. "
          "Forecasts are weak and are shown with their base rate.")


def _planner_text() -> str:
    import contextlib
    import io
    from ahis.config import load_config
    from ahis.planner import evaluate as ev, report, solver as sv
    cfg = load_config()
    month = "2026-05"
    world = ev.load_world(cfg)
    problem = ev.make_problem(world, month, cfg)
    return report.describe_plan(problem, sv.optimized(problem), month, 3)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auto", action="store_true", help="no pauses between steps")
    ap.add_argument("--only", default="", help="comma-separated step keys to run")
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    ap.add_argument("--acn", default=None, help="show this report in step 1 (default: a fixed test-split report)")
    ap.add_argument("--no-planner", action="store_true", help="leave out the optional planner step")
    ap.add_argument("--save", default=None, help="also write the output to this file")
    a = ap.parse_args()

    missing = flow.missing_artifacts(ROOT)
    if missing:
        print("The demo cannot run yet. Missing:", file=sys.stderr)
        for m in missing:
            print("  - " + m, file=sys.stderr)
        print("See docs/DEMO.md, section 'Before you start'.", file=sys.stderr)
        return 2

    try:
        import pandas as pd
        from ahis.assistant import verify
        from ahis.assistant.compose import answer
        corpus = verify.Corpus.from_clean()
        labels = pd.read_csv(ROOT / "data/processed/labels/labels_long.csv", dtype={"acn": str})
        steps = flow.build_steps(answer=answer, corpus=corpus, labels=labels, check_answer=verify.check_answer,
                                 planner_text=None if a.no_planner else _planner_text, acn=a.acn, root=ROOT)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        print(f"The demo cannot start: {e}", file=sys.stderr)
        return 2

    if a.list:
        for s in steps:
            print(f"{s.key:9s} {s.title}")
        return 0
    only = {k.strip() for k in a.only.split(",") if k.strip()}
    unknown = only - {s.key for s in steps}
    if unknown:
        print(f"unknown step(s): {', '.join(sorted(unknown))}; use --list", file=sys.stderr)
        return 2

    out = []

    def emit(text=""):
        print(text)
        out.append(text)

    emit(BANNER)
    for s in steps:
        if only and s.key not in only:
            continue
        emit("\n" + "=" * 100)
        emit(s.title)
        emit("=" * 100)
        try:
            emit(s.run())
        except Exception as e:                       # a failing step must not end the demo with a traceback
            emit(f"[this step failed: {type(e).__name__}: {e}; see docs/DEMO.md, 'If a step fails']")
        emit(f"\nNotice: {s.notice}")
        if not a.auto and sys.stdin.isatty():
            input("\n[Enter for the next step] ")
    if a.save:
        p = Path(a.save)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(out) + "\n", encoding="utf-8")
        print(f"\nsaved to {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
