"""Load NASA ASRS Database Online CSV exports into one clean table.

IMPORTANT: this was written from NASA's field documentation and a public mirror's column names,
NOT from a real download. The first job in Week 1 is to run it on a real 100-row export and fix
whatever differs (see docs/data_download_guide.md). To make that easy it accepts both layouts we
expect:
  * two header rows (row 1 = section names, row 2 = field names), and
  * one header row of flattened names such as "Time__Date" / "Place__Locale_Reference".

What it relies on (from the ASRS field documentation):
  * Date is "yyyymm", i.e. month-level only.
  * Locale Reference holds the airport ID (e.g. "ORD.Airport").
  * Coded fields can hold several values; we split on ";" (VERIFY on the real file).
  * The online export is capped at 5,000 records per download (confirmed 2026-09-24 against the
    real dbol.html tool - it refuses to export more and shows a dialog), so a file with exactly
    5,000 rows was almost certainly cut off. load_dir() warns about this.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pandas as pd

from . import taxonomy
from ..data import airports

EXPORT_CAP = 5_000

# Regexes over flattened, normalised column names (see flat_name).
PATTERNS = {
    "acn": r"(^|__)acn$",
    "date": r"(^|__)date$",
    "locale": r"locale_reference$",
    "state": r"state_reference$",
    "flight_phase": r"flight_phase$",
    "anomaly": r"(^|__)anomaly$",
    "contributing": r"contributing_factors",
    "primary": r"primary_problem$",
    "human_factors": r"human_factors$",
    "narrative": r"narrative",
    "synopsis": r"synopsis$",
}
REQUIRED = ("acn", "date", "locale")

LIST_COLUMNS = ["anomaly", "contributing_factors", "primary_problem", "human_factors", "hazard_categories"]


# ---------------------------------------------------------------- column names

def _norm_part(s) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def flat_name(name: str) -> str:
    """'Aircraft_1__Flight_Phase' / 'Aircraft 1' + 'Flight Phase' -> 'aircraft_1__flight_phase'."""
    return "__".join(_norm_part(p) for p in str(name).split("__"))


def _dedupe(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        if n in seen:
            seen[n] += 1
            out.append(f"{n}__dup{seen[n]}")
        else:
            seen[n] = 0
            out.append(n)
    return out


def _is_two_row_header(row1: list[str], row2: list[str]) -> bool:
    keys = {"date", "locale_reference"}
    return bool(keys & {_norm_part(c) for c in row2}) and not (keys & {_norm_part(c) for c in row1})


def read_raw(path: str | Path) -> pd.DataFrame:
    """Read one ASRS CSV into a DataFrame of strings with flattened column names."""
    path = Path(path)
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rdr = csv.reader(f)
        row1 = next(rdr)
        row2 = next(rdr, None)
    if row2 is not None and _is_two_row_header(row1, row2):
        cols = _dedupe([flat_name(f"{s}__{fld}") for s, fld in zip(row1, row2)])
        return pd.read_csv(path, header=None, skiprows=2, names=cols, dtype=str,
                           keep_default_na=False, encoding="utf-8-sig")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = _dedupe([flat_name(c) for c in df.columns])
    return df


# ---------------------------------------------------------------- value parsing

def parse_month(value) -> str:
    """'201903' / '201903.0' / '2019-03' / '2019-03-15' -> '2019-03'. Anything else -> ''."""
    s = str(value or "").strip()
    if re.fullmatch(r"\d{6}\.0+", s):  # 201903.0 (a number that went through a float)
        s = s.split(".")[0]
    digits = re.sub(r"\D", "", s)
    if len(digits) < 6:
        return ""
    year, month = int(digits[:4]), int(digits[4:6])
    if not (1980 <= year <= 2100 and 1 <= month <= 12):
        return ""
    return f"{year:04d}-{month:02d}"


def split_multi(value) -> list[str]:
    """Split a multi-value coded field on ';' (VERIFY the separator on the real export)."""
    return [p.strip() for p in str(value or "").split(";") if p.strip()]


def _first_col(cols: list[str], key: str) -> str | None:
    m = [c for c in cols if re.search(PATTERNS[key], c)]
    return m[0] if m else None


def _all_cols(cols: list[str], key: str) -> list[str]:
    return [c for c in cols if re.search(PATTERNS[key], c)]


def _union_lists(raw: pd.DataFrame, cols: list[str]) -> pd.Series:
    if not cols:
        return pd.Series([[] for _ in range(len(raw))], index=raw.index)
    def combine(row):
        seen, out = set(), []
        for c in cols:
            for v in split_multi(row[c]):
                if v not in seen:
                    seen.add(v)
                    out.append(v)
        return out
    return raw[cols].apply(combine, axis=1)


# ---------------------------------------------------------------- standardise

def standardize(raw: pd.DataFrame, tax: dict | None = None) -> pd.DataFrame:
    """Turn a raw ASRS table into the clean schema used everywhere else."""
    cols = list(raw.columns)
    missing = [k for k in REQUIRED if _first_col(cols, k) is None]
    if missing:
        raise ValueError(
            f"Could not find required column(s) {missing}. Columns seen (first 40): {cols[:40]}. "
            "Adjust PATTERNS in src/ahis/asrs/loader.py to match the real export."
        )
    out = pd.DataFrame(index=raw.index)
    out["acn"] = raw[_first_col(cols, "acn")].str.strip()
    out["month"] = raw[_first_col(cols, "date")].map(parse_month)

    parsed = raw[_first_col(cols, "locale")].map(airports.parse_locale)
    out["airport"] = parsed.map(lambda t: t[0])
    out["locale_type"] = parsed.map(lambda t: t[1])
    out["airport_resolved"] = [airports.is_airport_resolved(c, t) for c, t in zip(out["airport"], out["locale_type"])]

    sc = _first_col(cols, "state")
    out["state"] = raw[sc].str.strip().str.upper() if sc else ""
    fp = _first_col(cols, "flight_phase")
    out["flight_phase"] = raw[fp].str.strip() if fp else ""

    out["anomaly"] = _union_lists(raw, _all_cols(cols, "anomaly"))
    out["contributing_factors"] = _union_lists(raw, _all_cols(cols, "contributing"))
    out["primary_problem"] = _union_lists(raw, _all_cols(cols, "primary"))
    out["human_factors"] = _union_lists(raw, _all_cols(cols, "human_factors"))

    ncols = [c for c in _all_cols(cols, "narrative") if "synopsis" not in c]
    out["narrative"] = raw[ncols].apply(lambda r: "\n\n".join(v.strip() for v in r if str(v).strip()), axis=1) if ncols else ""
    sy = _first_col(cols, "synopsis")
    out["synopsis"] = raw[sy].str.strip() if sy else ""

    tax = tax or taxonomy.load_taxonomy()
    out["hazard_categories"] = out["anomaly"].map(lambda a: sorted(taxonomy.map_hazard_categories(a, tax)))
    return out


def load_dir(raw_dir: str | Path, *, export_cap: int = EXPORT_CAP) -> tuple[pd.DataFrame, dict]:
    """Load every CSV under raw_dir, standardise, and drop duplicate ACNs.

    Returns (clean_df, stats). stats["warnings"] lists problems worth fixing before trusting counts.
    """
    raw_dir = Path(raw_dir)
    files = sorted(raw_dir.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files under {raw_dir}. See docs/data_download_guide.md.")
    frames, warnings = [], []
    rows_in = 0
    for fp in files:
        raw = read_raw(fp)
        rows_in += len(raw)
        if len(raw) >= export_cap:
            warnings.append(f"{fp.name}: {len(raw)} rows = the export cap. This file is probably truncated; "
                            "re-download it in smaller date slices.")
        frames.append(standardize(raw))
    df = pd.concat(frames, ignore_index=True)
    n_before = len(df)
    df = df.drop_duplicates(subset="acn", keep="first").reset_index(drop=True)
    stats = {
        "files": len(files),
        "rows_in": rows_in,
        "duplicates_dropped": n_before - len(df),
        "rows_out": len(df),
        "missing_month": int((df["month"] == "").sum()),
        "warnings": warnings,
    }
    if stats["missing_month"]:
        warnings.append(f"{stats['missing_month']} rows have no parsable date.")
    return df, stats


# ---------------------------------------------------------------- read / write clean table

def write_clean(df: pd.DataFrame, path: str | Path) -> None:
    out = df.copy()
    for c in LIST_COLUMNS:
        out[c] = out[c].map(json.dumps)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


def read_clean(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in LIST_COLUMNS:
        df[c] = df[c].map(lambda s: json.loads(s) if s else [])
    df["airport_resolved"] = df["airport_resolved"].map(lambda v: str(v) == "True")
    return df


def value_counts_report(df: pd.DataFrame, top: int = 60) -> str:
    """Markdown listing of the distinct coded values that really occur. Use it to check and
    freeze configs/taxonomy_v1.yaml."""
    lines = ["# Distinct coded values in this export", ""]
    for col in ["anomaly", "contributing_factors", "primary_problem", "human_factors"]:
        counts = pd.Series([v for vals in df[col] for v in vals]).value_counts()
        lines += [f"## {col} ({len(counts)} distinct)", "", "| value | count |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in counts.head(top).items()]
        lines.append("")
    fp = df["flight_phase"].value_counts()
    lines += [f"## flight_phase ({len(fp)} distinct)", "", "| value | count |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in fp.head(top).items()]
    return "\n".join(lines) + "\n"
