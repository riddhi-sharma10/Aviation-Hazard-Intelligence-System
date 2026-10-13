"""Check extraction records against the schema and taxonomy. Parth runs this before handing records
to Manya (signal table) and Mehak (knowledge graph).

    python scripts/validate_records.py schemas/example_record.json
    python scripts/validate_records.py data/interim/records.jsonl     # one JSON object per line
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.schema import validate_record  # noqa: E402


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = Path(sys.argv[1])
    text = path.read_text(encoding="utf-8")
    records = [json.loads(line) for line in text.splitlines() if line.strip()] if path.suffix == ".jsonl" \
        else [json.loads(text)]
    bad = 0
    for i, rec in enumerate(records):
        problems = validate_record(rec)
        if problems:
            bad += 1
            print(f"record {i} (acn={rec.get('acn')}):")
            for p in problems:
                print(f"  - {p}")
    print(f"{len(records) - bad}/{len(records)} records valid")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
