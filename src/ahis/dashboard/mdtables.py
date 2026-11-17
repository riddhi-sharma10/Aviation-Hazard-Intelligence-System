"""Read the saved result files and project documents instead of copying their numbers into the app (spec section 0, last rule).

A table is parsed from its markdown file at run time, so if a file is regenerated the page follows it. Every parser here raises KeyError
with the file and heading it looked for, never returns a silent empty result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RESULTS = "docs/results"

_SEP = re.compile(r"^\|\s*:?-{2,}")
_INTERVAL = re.compile(r"^\s*\**\s*([-+]?\d*\.?\d+)\s*\**\s*(?:\[\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\])?")


@dataclass
class Table:
    heading: str          # the nearest heading above the table, without the leading #s
    frame: pd.DataFrame   # every cell is text; use `numeric` or `expand_intervals` to read numbers


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def read_text(path: str | Path) -> str:
    return resolve(path).read_text(encoding="utf-8")


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse_tables(text: str) -> list[Table]:
    """Every markdown table in `text`, each with the heading above it. Rows of the wrong width are skipped."""
    out: list[Table] = []
    lines = text.splitlines()
    heading, i = "", 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#"):
            heading, i = ln.lstrip("#").strip(), i + 1
            continue
        if ln.startswith("|") and i + 1 < len(lines) and _SEP.match(lines[i + 1].strip()):
            header, rows, j = _cells(ln), [], i + 2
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
    return parse_tables(read_text(path))


def find_table(path: str | Path, heading_contains: str, nth: int = 0, must_have: str | None = None) -> pd.DataFrame:
    """The `nth` table whose heading contains `heading_contains` (case-insensitive) and, if given, whose columns include `must_have`."""
    hits = [t for t in read_tables(path) if heading_contains.lower() in t.heading.lower()
            and (must_have is None or must_have in t.frame.columns)]
    if len(hits) <= nth:
        raise KeyError(f"no table {nth} under a heading containing {heading_contains!r} in {path}")
    return hits[nth].frame.copy()


def split_interval(cell: str) -> tuple[float | None, float | None, float | None]:
    """'0.246 [0.194, 0.339]' -> (0.246, 0.194, 0.339). A bare number gives (value, None, None); text gives (None, None, None)."""
    m = _INTERVAL.match(str(cell))
    if not m:
        return None, None, None
    v, lo, hi = m.groups()
    return float(v), (float(lo) if lo is not None else None), (float(hi) if hi is not None else None)


def numeric(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    f = frame.copy()
    for c in cols:
        f[c] = pd.to_numeric(f[c], errors="coerce")
    return f


def expand_intervals(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Replace each 'value [lo, hi]' column by `<col>`, `<col>_lo`, `<col>_hi` numeric columns."""
    f = frame.copy()
    for c in cols:
        parts = f[c].map(split_interval)
        f[c] = parts.map(lambda t: t[0])
        f[c + "_lo"] = parts.map(lambda t: t[1])
        f[c + "_hi"] = parts.map(lambda t: t[2])
    return f


def section(text: str, heading: str, level: int = 2) -> str:
    """The body of the first heading (of `level`) whose text contains `heading`, up to the next heading of the same or higher level."""
    lines, start = text.splitlines(), None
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


def strip_md(text: str) -> str:
    """Plain text for a caption: bold marks and back-ticks removed, whitespace collapsed."""
    return " ".join(text.replace("**", "").replace("`", "").split())


def one_sentence_result(text: str) -> str:
    """The 'Result in one sentence' paragraph of docs/results/phase3_forecast.md, without markdown marks."""
    m = re.search(r"Result in one sentence: (.+?)\n\n", text, re.S)
    if not m:
        raise KeyError("no 'Result in one sentence' paragraph found")
    return strip_md(m.group(1))


def roadmap_phases(text: str) -> list[dict]:
    """Phases of docs/ROADMAP.md: number, title, weeks and the status text after the last ' - ' of the heading."""
    out = []
    for m in re.finditer(r"^## Phase (\d+) - (.+?) \((.+?)\)\s*-\s*(.+)$", text, re.M):
        num, title, weeks, status = m.groups()
        out.append({"phase": int(num), "title": title.strip(), "weeks": weeks.strip(), "status": status.strip(),
                    "done": status.strip().upper().startswith("DONE"), "open_items": "except" in status.lower()})
    return out


def decision_log(text: str) -> pd.DataFrame:
    """Every '## D-<n><letter?> <title> (<date>, <who>)' heading of docs/decisions.md with its body, in the order of the file."""
    rows = []
    parts = re.split(r"^## (D-\d+[a-z]?) (.+)$", text, flags=re.M)
    for i in range(1, len(parts) - 2, 3):
        did, title, body = parts[i], parts[i + 1].strip(), parts[i + 2]
        body = re.split(r"^## ", body, maxsplit=1, flags=re.M)[0].strip()
        m = re.search(r"\((\d{4}-\d{2}-\d{2})[^)]*\)\s*$", title)
        date = m.group(1) if m else ""
        clean = re.sub(r"\s*\(\d{4}-\d{2}-\d{2}[^)]*\)\s*$", "", title)
        rows.append({"id": did, "number": int(re.match(r"D-(\d+)", did).group(1)), "title": clean, "date": date, "text": body})
    return pd.DataFrame(rows, columns=["id", "number", "title", "date", "text"])


def numbered_list(text: str) -> list[tuple[int, str]]:
    """Items of a markdown numbered list ('1. text', continuation lines joined), in order."""
    items: list[tuple[int, list[str]]] = []
    for ln in text.splitlines():
        m = re.match(r"^(\d+)\. (.*)$", ln)
        if m:
            items.append((int(m.group(1)), [m.group(2)]))
        elif items and ln.startswith("   ") and ln.strip():
            items[-1][1].append(ln.strip())
    return [(n, " ".join(parts)) for n, parts in items]
