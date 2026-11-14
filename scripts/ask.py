"""Ask the assistant one question and print the answer and its citations.

  python scripts/ask.py "How is fatigue associated with workload?"
  python scripts/ask.py "Show me reports about ground excursions" --json

Report questions need Manya's retrieval module and forecast questions need Riddhi's forecast_evidence; until they are on main the
script says which one is missing. Link questions need data/processed/graph/ahis_graph.json (python scripts/build_graph.py).
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ahis.assistant.compose import answer  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--json", action="store_true", help="print the full Answer as JSON")
    a = ap.parse_args()
    try:
        ans = answer(a.question)
    except (RuntimeError, FileNotFoundError) as e:
        print(f"cannot answer yet: {e}", file=sys.stderr)
        sys.exit(2)
    if a.json:
        print(json.dumps(dataclasses.asdict(ans), indent=2, default=str))
        return
    print(ans.text)
    print()
    if ans.refused:
        print(f"[refused: {ans.reason}]")
    for ev in ans.citations:
        acns = ", ".join(ev.acns[:8]) + (" ..." if len(ev.acns) > 8 else "")
        print(f"[{ev.kind}] {ev.claim}" + (f"  ACNs: {acns}" if acns else ""))


if __name__ == "__main__":
    main()
