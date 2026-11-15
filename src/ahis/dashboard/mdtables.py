"""Read the saved result files (docs/results/*.md) instead of copying their numbers into the app.

The dashboard shows the numbers that the write-ups contain, so a table is parsed from its markdown file at run time. If a file is
regenerated, the page follows it. A number is therefore never typed into the dashboard by hand.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "docs" / "results"

_SEP = re.compile(r"^\|\s*:?-{2,}")
_INTERVAL = re.compile(r"^\s*\**\s*([-+]?\d*\.?\d+)\s*\**\s*(?:\[\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\])?")


@dataclass
class Table:
    heading: str          # the nearest heading above the table (without the leading #s)
    frame: pd.DataFrame   # every cell is text; use `numeric` or `split_interval` to read numbers


def _cells(line: str) -> list[str]:
    inner = line.strip().strip("|")
    return [c.strip() for c in inner.split("|")]


def parse_tables(text: str) -> list[Table]:
    """Every markdown table in `text`, each with the heading above it. Rows with the wrong width are skipped."""
    out: list[Table] = []
    lines = text.splitlines()
    heading, i = "", 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#"):
            heading = ln.lstrip("#").strip()
            i += 1
            continue
        if ln.startswith("|") and i + 1 < len(lines) and _SEP.match(lines[i + 1].strip()):
            header = _cells(ln)
            rows, j = [], i + 2
            while j < len(lines) and lines[j].startswith("|"):
                row = _cells(lines[j])
                if len(row) == len(header):
                    rows.append(row)
                j += 1
            out.append(Table(heading, pd.DataFrame(rows, columns=header)))
            i = j
            continue
        i += 1
    return out


def read_tables(path: str | Path) -> list[Table]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return parse_tables(p.read_text(encoding="utf-8"))


def find_table(path: str | Path, heading_contains: str, nth: int = 0, must_have: str | None = None) -> pd.DataFrame:
    """The `nth` table whose heading contains `heading_contains` (case-insensitive) and, if given, whose columns include `must_have`."""
    hits = [t for t in read_tables(path)
            if heading_contains.lower() in t.heading.lower() and (must_have is None or must_have in t.frame.columns)]
    if len(hits) <= nth:
        raise KeyError(f"no table {nth} under a heading containing {heading_contains!r} in {path}")
    return hits[nth].frame.copy()


def split_interval(cell: str) -> tuple[float | None, float | None, float | None]:
    """'0.246 [0.194, 0.339]' -> (0.246, 0.194, 0.339). A bare number gives (value, None, None). '90%' style text is not handled."""
    m = _INTERVAL.match(str(cell))
    if not m:
        return None, None, None
    v, lo, hi = m.groups()
    return float(v), (float(lo) if lo is not None else None), (float(hi) if hi is not None else None)


def numeric(frame: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Convert the named columns (default: every column that is entirely numeric text) to numbers."""
    f = frame.copy()
    for c in (cols or list(f.columns)):
        conv = pd.to_numeric(f[c], errors="coerce")
        if cols is not None or conv.notna().all():
            f[c] = conv
    return f


def expand_intervals(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Replace each 'value [lo, hi]' column by three numeric columns `<col>`, `<col>_lo`, `<col>_hi`."""
    f = frame.copy()
    for c in cols:
        parts = f[c].map(split_interval)
        f[c] = parts.map(lambda t: t[0])
        f[c + "_lo"] = parts.map(lambda t: t[1])
        f[c + "_hi"] = parts.map(lambda t: t[2])
    return f


def read_text(path: str | Path) -> str:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return p.read_text(encoding="utf-8")


def section(text: str, heading: str, level: int = 2) -> str:
    """The body of the first heading whose text contains `heading`, up to the next heading of the same or a higher level."""
    lines = text.splitlines()
    start = None
    prefix = "#" * level + " "
    for i, ln in enumerate(lines):
        if ln.startswith(prefix) and heading.lower() in ln.lower():
            start = i + 1
            break
    if start is None:
        raise KeyError(f"no level-{level} heading containing {heading!r}")
    body = []
    for ln in lines[start:]:
        if re.match(r"^#{1,%d} " % level, ln):
            break
        body.append(ln)
    return "\n".join(body).strip()


def one_sentence_result(text: str) -> str:
    """The 'Result in one sentence' line of docs/results/phase3_forecast.md, with the markdown bold marks removed."""
    m = re.search(r"Result in one sentence: (.+?)\n\n", text, re.S)
    if not m:
        raise KeyError("no 'Result in one sentence' paragraph found")
    return " ".join(m.group(1).split()).replace("**", "")


def roadmap_phases(text: str) -> list[dict]:
    """The phases of docs/ROADMAP.md: number, title, week range and the status text after the last ' - ' of the heading."""
    out = []
    for m in re.finditer(r"^## Phase (\d+) - (.+?) \((.+?)\)\s*-\s*(.+)$", text, re.M):
        num, title, weeks, status = m.groups()
        out.append({"phase": int(num), "title": title.strip(), "weeks": weeks.strip(), "status": status.strip(),
                    "done": status.strip().upper().startswith("DONE"),
                    "open_items": "except" in status.lower() or "open" in status.lower()})
    return out
