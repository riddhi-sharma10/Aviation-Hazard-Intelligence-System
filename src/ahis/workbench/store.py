"""The report store: every ASRS report in one local SQLite file, so a cited ACN opens instantly.

Loading the 51k-narrative CSV at start-up takes a minute and a lot of memory; a client who clicks an ACN should not wait for it.
The store is built once (`scripts/build_workbench.py`) from the cleaned reports and the assistant's index metadata, and read
with one indexed query per lookup. The analysts' codes ("human") and the reader's labels ("predicted") are kept apart, as the
assistant does (D-33): a label shown next to a report always says which of the two it is.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

COLUMNS = ["acn", "month", "airport", "region", "flight_phase", "narrative", "human_codes", "predicted", "hazard_categories"]


def build_store(clean: pd.DataFrame, meta: pd.DataFrame, path: str | Path, log=print) -> int:
    """Write the store. `clean` is the cleaned ASRS table, `meta` the assistant index metadata (region, human codes, predicted labels).

    Returns the number of reports written. An existing file is replaced.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    c = clean.copy()
    c["acn"] = c["acn"].astype(str)
    m = meta.copy()
    m["acn"] = m["acn"].astype(str)
    m = m.drop_duplicates("acn").set_index("acn")
    c = c.drop_duplicates("acn")
    c = c[c["acn"].isin(m.index)].copy()
    c["region"] = c["acn"].map(m["region"])
    c["human_codes"] = c["acn"].map(m["human_codes"]).fillna("{}")
    c["predicted"] = c["acn"].map(m["predicted_labels"]).fillna("{}")
    c["hazard_categories"] = c["acn"].map(m["hazard_categories"]).fillna("[]")
    c["flight_phase"] = c.get("flight_phase", "").fillna("") if "flight_phase" in c else ""
    c["airport"] = c["airport"].where(c["airport_resolved"].astype(bool), "")
    out = c[COLUMNS]
    con = sqlite3.connect(tmp)
    try:                      # `with con` only commits; Windows will not rename a file whose connection is still open
        with con:
            con.execute("CREATE TABLE reports (acn TEXT PRIMARY KEY, month TEXT, airport TEXT, region TEXT, flight_phase TEXT, narrative TEXT, "
                        "human_codes TEXT, predicted TEXT, hazard_categories TEXT) WITHOUT ROWID")
            out.to_sql("reports", con, if_exists="append", index=False, chunksize=5000)
            con.execute("CREATE INDEX idx_reports_month ON reports(month)")
            con.execute("CREATE INDEX idx_reports_region ON reports(region, month)")
    finally:
        con.close()
    tmp.replace(path)
    log(f"report store: {len(out):,} reports written to {path}")
    return len(out)


def _row(r: sqlite3.Row, with_text: bool) -> dict:
    d = {"acn": r["acn"], "month": r["month"], "airport": r["airport"], "region": r["region"], "flight_phase": r["flight_phase"],
         "human_codes": json.loads(r["human_codes"] or "{}"), "predicted": json.loads(r["predicted"] or "{}"),
         "hazard_categories": json.loads(r["hazard_categories"] or "[]")}
    if with_text:
        d["narrative"] = r["narrative"]
    else:
        d["snippet"] = (r["narrative"] or "")[:260]
    return d


class ReportStore:
    def __init__(self, path: str | Path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; build it with: python scripts/build_workbench.py")
        self.path = path
        self._con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
        self._con.row_factory = sqlite3.Row

    def close(self) -> None:
        self._con.close()

    def count(self) -> int:
        return int(self._con.execute("SELECT COUNT(*) FROM reports").fetchone()[0])

    def month_range(self) -> tuple[str, str]:
        r = self._con.execute("SELECT MIN(month), MAX(month) FROM reports WHERE month <> ''").fetchone()
        return r[0], r[1]

    def get(self, acn: str) -> dict | None:
        r = self._con.execute("SELECT * FROM reports WHERE acn = ?", (str(acn),)).fetchone()
        return _row(r, True) if r else None

    def many(self, acns: list[str], with_text: bool = False) -> list[dict]:
        """The reports for these ACNs, in the order given; unknown ACNs are skipped."""
        acns = [str(a) for a in dict.fromkeys(acns)]
        if not acns:
            return []
        marks = ",".join("?" * len(acns))
        rows = {r["acn"]: r for r in self._con.execute(f"SELECT * FROM reports WHERE acn IN ({marks})", acns)}
        return [_row(rows[a], with_text) for a in acns if a in rows]

    def in_series(self, region: str, category: str, month: str, limit: int = 50) -> list[dict]:
        """Reports of one region and month that carry the hazard category (from the analysts' anomaly codes)."""
        rows = self._con.execute("SELECT * FROM reports WHERE region = ? AND month = ? AND hazard_categories LIKE ? ORDER BY acn LIMIT ?",
                                 (region, month, f'%"{category}"%', limit)).fetchall()
        return [_row(r, False) for r in rows]

    def sample(self, n: int = 60, since: str = "2024-01", seed: int = 7) -> list[dict]:
        """A reproducible sample of real reports (narrative, month, ACN) for trying the upload flow."""
        rows = self._con.execute("SELECT acn, month, narrative FROM reports WHERE month >= ? AND length(narrative) > 400 ORDER BY (acn * ?) % 9973, acn LIMIT ?",
                                 (since, seed, n)).fetchall()
        return [{"id": r["acn"], "date": r["month"], "narrative": r["narrative"]} for r in rows]
