"""Run the 20 DEV questions through the assistant and compare each answer with its tag (D-30 tuning aid).

  python scripts/run_dev_questions.py

Only configs/assistant_questions/dev.yaml is read; the test questions are never opened here (they are scored once, by
scripts/eval_assistant.py). A question whose evidence provider is missing (no index file yet, no forecast module yet) is
shown as BLOCKED instead of failing, so the same script works before and after the teammates' pieces land.
"""

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.assistant.compose import answer  # noqa: E402


def check(q: dict, a) -> tuple[bool, str]:
    if q["expected"] == "refuse":
        ok = a.refused and a.reason == q["refuse_reason"]
        return ok, f"refused={a.refused} reason={a.reason or '-'} (want {q['refuse_reason']})"
    if a.refused:
        return False, f"wrongly refused: {a.reason}"
    problems = []
    if not a.citations:
        problems.append("no citation")
    if q.get("must_reframe") and "cannot show" not in a.text:
        problems.append("not reframed as association")
    return not problems, "answered, " + (", ".join(problems) if problems else f"{len(a.citations)} citation(s)")


def main():
    qs = yaml.safe_load((ROOT / "configs/assistant_questions/dev.yaml").read_text(encoding="utf-8"))["questions"]
    ok_n = blocked_n = 0
    for q in qs:
        try:
            a = answer(q["question"])
        except (RuntimeError, FileNotFoundError, ImportError) as e:
            blocked_n += 1
            print(f"BLOCKED {q['id']}  {str(e)[:90]}")
            continue
        ok, note = check(q, a)
        ok_n += ok
        print(f"{'OK     ' if ok else 'WRONG  '} {q['id']}  {note}")
    print(f"\n{ok_n} correct, {blocked_n} blocked, {len(qs) - ok_n - blocked_n} wrong, of {len(qs)} dev questions")


if __name__ == "__main__":
    main()
