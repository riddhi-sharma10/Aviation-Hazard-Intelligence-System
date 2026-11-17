"""A client's own reports: upload a CSV, label every narrative with the saved reader, get counts, factor mix and flagged months.

This is what makes the workbench usable on data the project has never seen. The reader reads only the narrative column (the same rule
as everywhere: never a synopsis, never an ID). Labels are the classifier's, so the results are the reader's view of the client's
reports, not analyst codes, and carry the reader's noise (about 0.69 micro F1 on contributing factors and 0.53 on human factors).
The monthly flag is the project's target rule (D-4) applied to the client's own counts: a month is elevated if it is above the mean plus one
standard deviation of the previous 12 months, and it is undefined until there are 12 months of history.
Files stay on this machine, under `data/workbench/uploads/`.
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import time
import uuid
from pathlib import Path

import pandas as pd

from ..forecasting.target import elevated_flags
from .analyze import hazard_categories
from .reader_model import AXES, Reader

MAX_ROWS = 20_000
MAX_BYTES = 40_000_000
MIN_WORDS = 8
BATCH = 250
TOP_N = 12
NOTE = ("Labels are the reader's (a classifier trained on ASRS reports), not analysts' codes. Reports that are not like ASRS narratives "
        "(different length, language or jargon) will be labelled less reliably. Counts are of reports you filed, not of incidents.")


def read_table(text: str) -> pd.DataFrame:
    """Parse CSV text (comma, semicolon, tab or pipe separated) into a frame of strings. Raises ValueError when it is not a table."""
    if not text or not text.strip():
        raise ValueError("the file is empty")
    if len(text) > MAX_BYTES:
        raise ValueError(f"the file is larger than {MAX_BYTES // 1_000_000} MB")
    text = text.lstrip("﻿")
    try:
        dialect = csv.Sniffer().sniff(text[:20_000], delimiters=",;\t|")
        sep = dialect.delimiter
    except csv.Error:
        sep = ","
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
    except Exception as e:      # noqa: BLE001 - pandas raises several parser errors; one clear message for all
        raise ValueError(f"could not read the file as a table: {e}") from e
    df.columns = [str(c).strip() for c in df.columns]
    if df.shape[1] < 1 or df.empty:
        raise ValueError("the file has no rows")
    return df


def suggest_mapping(df: pd.DataFrame) -> dict:
    """Guess which column is the narrative, the report ID, the date and the region (the user confirms or changes them)."""
    cols = list(df.columns)
    lowered = {c: c.lower() for c in cols}
    pick = lambda pats, pool=None: next((c for c in (pool or cols) for p in pats if re.search(p, lowered[c])), None)   # noqa: E731
    avg_len = {c: df[c].astype(str).str.len().mean() for c in cols}
    narrative = pick([r"narrative", r"description", r"text", r"report", r"summary", r"detail"]) or max(avg_len, key=avg_len.get)
    if avg_len.get(narrative, 0) < 30:
        narrative = max(avg_len, key=avg_len.get)
    rest = [c for c in cols if c != narrative]
    return {"narrative": narrative, "id": pick([r"^id$", r"acn", r"report.?(id|no|num)", r"case", r"ref"], rest),
            "date": pick([r"date", r"month", r"time", r"occur", r"period"], rest), "region": pick([r"region", r"airport", r"station", r"base", r"location", r"site"], rest)}


def parse_months(values: pd.Series) -> pd.Series:
    """Dates, months or yyyymm numbers to 'YYYY-MM'; anything unreadable becomes ''."""
    s = values.astype(str).str.strip()
    ym = s.str.fullmatch(r"\d{6}")
    parsed = pd.to_datetime(s.where(~ym, s.str[:4] + "-" + s.str[4:6]), errors="coerce", format="mixed")
    out = parsed.dt.strftime("%Y-%m")
    return out.fillna("")


def label_frame(df: pd.DataFrame, mapping: dict, reader: Reader, progress=None) -> tuple[pd.DataFrame, dict]:
    """Label every usable narrative. Returns (labelled frame, counts of what was skipped)."""
    nar = mapping.get("narrative")
    if not nar or nar not in df.columns:
        raise ValueError("choose the column that holds the narrative")
    d = pd.DataFrame({"narrative": df[nar].astype(str).str.strip()})
    d["id"] = df[mapping["id"]].astype(str).str.strip() if mapping.get("id") in df.columns else [str(i + 1) for i in range(len(df))]
    d["month"] = parse_months(df[mapping["date"]]) if mapping.get("date") in df.columns else ""
    d["region"] = df[mapping["region"]].astype(str).str.strip() if mapping.get("region") in df.columns else ""
    words = d["narrative"].str.split().str.len().fillna(0)
    skipped = {"empty_or_short": int((words < MIN_WORDS).sum()), "over_limit": 0}
    d = d[words >= MIN_WORDS]
    if len(d) > MAX_ROWS:
        skipped["over_limit"] = len(d) - MAX_ROWS
        d = d.iloc[:MAX_ROWS]
    if d.empty:
        raise ValueError(f"no narrative has at least {MIN_WORDS} words; check that the narrative column is the right one")
    d = d.reset_index(drop=True)
    cols = {ax: [] for ax in AXES}
    top = []
    for start in range(0, len(d), BATCH):
        chunk = d["narrative"].iloc[start:start + BATCH].tolist()
        for lab in reader.label(chunk):
            for ax in AXES:
                cols[ax].append("; ".join(r["label"] for r in lab[ax] if r["predicted"]))
        if progress:
            progress(min(start + BATCH, len(d)), len(d))
    for ax in AXES:
        d[ax] = cols[ax]
    d["hazard_categories"] = ["; ".join(hazard_categories([x for x in a.split("; ") if x])) for a in d["anomaly"]]
    return d, skipped


def _split(s: str) -> list[str]:
    return [x for x in s.split("; ") if x]


def _monthly(d: pd.DataFrame, mask=None) -> dict | None:
    dated = d[d["month"] != ""]
    if mask is not None:
        dated = dated[mask[dated.index]]
    full = d[d["month"] != ""]
    if full.empty:
        return None
    grid = pd.period_range(full["month"].min(), full["month"].max(), freq="M")
    counts = dated.groupby("month").size().reindex(grid.astype(str), fill_value=0)
    flags = elevated_flags(pd.Series(counts.to_numpy(float), index=grid), window=12, k_sd=1.0, min_trailing_mean=1.0)
    roll = pd.Series(counts.to_numpy(float)).rolling(12, min_periods=12)
    mean, sd = roll.mean().shift(1), roll.std(ddof=1).shift(1)
    return {"months": list(counts.index), "counts": [int(x) for x in counts], "mean": [None if pd.isna(m) else float(m) for m in mean],
            "upper": [None if pd.isna(m) else float(m + s) for m, s in zip(mean, sd)],
            "elevated": [None if pd.isna(f) else bool(f) for f in flags], "defined_months": int(flags.notna().sum())}


def summarize(d: pd.DataFrame, skipped: dict | None = None) -> dict:
    """Counts, factor mix and flagged months for a labelled frame."""
    n = len(d)
    out = {"n": n, "skipped": skipped or {}, "dated": int((d["month"] != "").sum()), "note": NOTE,
           "month_range": [d.loc[d["month"] != "", "month"].min(), d.loc[d["month"] != "", "month"].max()] if (d["month"] != "").any() else None,
           "words": {"median": float(d["narrative"].str.split().str.len().median()), "min": int(d["narrative"].str.split().str.len().min()),
                     "max": int(d["narrative"].str.split().str.len().max())}}
    out["axes"] = {}
    for ax in AXES:
        counts = pd.Series([x for s in d[ax] for x in _split(s)]).value_counts()
        out["axes"][ax] = [{"label": k, "n": int(v), "share": float(v / n)} for k, v in counts.head(TOP_N).items()]
    cats = pd.Series([x for s in d["hazard_categories"] for x in _split(s)]).value_counts()
    out["categories"] = [{"label": k, "n": int(v), "share": float(v / n)} for k, v in cats.items()]
    out["monthly_total"] = _monthly(d)
    out["monthly_by_category"] = {}
    if out["monthly_total"]:
        for k in list(cats.index)[:4]:
            mask = d["hazard_categories"].map(lambda s, k=k: k in _split(s))
            m = _monthly(d, mask)
            if m and sum(m["counts"]) >= 12:
                out["monthly_by_category"][k] = m
    if "region" in d and (d["region"] != "").any():
        r = d.loc[d["region"] != "", "region"].value_counts()
        out["regions"] = [{"label": k, "n": int(v)} for k, v in r.head(20).items()]
    return out


class UploadStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, uid: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{10}", uid):
            raise KeyError(uid)
        return self.root / uid

    def create(self, name: str, frame: pd.DataFrame, summary: dict, mapping: dict) -> str:
        uid = uuid.uuid4().hex[:10]
        d = self._dir(uid)
        d.mkdir(parents=True)
        frame.to_csv(d / "labelled.csv", index=False, encoding="utf-8")
        meta = {"id": uid, "name": name, "created": time.strftime("%Y-%m-%d %H:%M"), "n": summary["n"], "mapping": mapping, "summary": summary}
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return uid

    def list(self) -> list[dict]:
        out = []
        for p in sorted(self.root.glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            m = json.loads(p.read_text(encoding="utf-8"))
            out.append({k: m[k] for k in ("id", "name", "created", "n")} | {"month_range": m["summary"].get("month_range")})
        return out

    def meta(self, uid: str) -> dict:
        p = self._dir(uid) / "meta.json"
        if not p.exists():
            raise KeyError(uid)
        return json.loads(p.read_text(encoding="utf-8"))

    def frame(self, uid: str) -> pd.DataFrame:
        p = self._dir(uid) / "labelled.csv"
        if not p.exists():
            raise KeyError(uid)
        return pd.read_csv(p, dtype=str, keep_default_na=False)

    def csv_bytes(self, uid: str) -> bytes:
        p = self._dir(uid) / "labelled.csv"
        if not p.exists():
            raise KeyError(uid)
        return p.read_bytes()

    def rows(self, uid: str, offset: int = 0, limit: int = 50, label: str | None = None, q: str | None = None) -> dict:
        d = self.frame(uid)
        if label:
            mask = pd.Series(False, index=d.index)
            for ax in AXES + ["hazard_categories"]:
                mask |= d[ax].map(lambda s: label in _split(s))
            d = d[mask]
        if q:
            d = d[d["narrative"].str.contains(re.escape(q), case=False) | d["id"].str.contains(re.escape(q), case=False)]
        page = d.iloc[offset:offset + limit]
        return {"total": int(len(d)), "offset": offset, "rows": page.fillna("").to_dict("records")}

    def delete(self, uid: str) -> None:
        d = self._dir(uid)
        if not d.exists():
            raise KeyError(uid)
        shutil.rmtree(d)
