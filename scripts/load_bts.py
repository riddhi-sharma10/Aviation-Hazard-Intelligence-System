"""Load BTS Reporting Carrier On-Time Performance data into airport-month, then region-month,
on-time / cancellation features.

Phase 0 prototype (D-9, 2026-10-19). BTS's modern data.bts.gov (Socrata) catalog returns 0 results
for plain page-text search (JS-rendered, not pursued). The real path is the legacy
transtats.bts.gov site's own download form, reached only by following real links - never by
guessing its obfuscated query strings (several guesses failed first):

    Homepage -> "Aviation" -> "Airline On-Time Performance Data" -> "Download"
    -> "Reporting Carrier On-Time Performance" field-selector page
       (DL_SelectFields.aspx?gnoyr_VQ=FGJ&QO_fu146_anzr=b0-gvzr)

That page has a real Filter Geography / Filter Year / Filter Period control (one state-or-All, one
year, one month - not a range) plus ~110 output-column checkboxes and a real submit button. Checking
Year, Month, Origin, OriginState, ArrDel15, Cancelled, CancellationCode, CarrierDelay, WeatherDelay,
NASDelay, SecurityDelay, LateAircraftDelay and clicking Download triggers a real file: the click
itself looks like a block at first (a `POST ... [ERR_ABORTED]` network entry, same signature as a
download, and the file does not land in ~/Downloads within ~30s) - but it is NOT blocked like ASRS,
it is just slower: BTS builds the zip server-side after the POST and it lands a bit later.

So this source is confirmed mechanically automatable, like NOAA, unlike ASRS. The filter only takes
ONE year + ONE month at a time, so the full project date range (2018-01 to 2026-05) is ~101
separate Download clicks - mechanical repetition, not a research problem. Only 2018-01 is pulled so
far as a proof of concept. Finishing the bulk pull (by hand - each one takes well under a minute in
a real browser - or by continuing the same browser-automation loop) is the one open item; see
docs/decisions.md D-9 and docs/PHASE0_CHECKLIST.md.

Each BTS download unzips to a CSV always named "T_ONTIME_REPORTING.csv" (BTS reuses the name every
time), so rename each one on extraction (e.g. T_ONTIME_2018-01.csv) before pulling the next month,
or a later pull silently overwrites an earlier one. This loader doesn't trust filenames anyway - it
reads YEAR/MONTH straight out of each file's own columns and dedups at the MONTH level (not file
level, and not row level - individual flight rows have no unique identifier in our column selection,
so two different on-time flights from one airport are indistinguishable and row-level dedup would
wrongly drop real flights). This makes it safe to mix monthly and yearly downloads: a yearly file
that overlaps a month you already have (e.g. a full-2018 file when 2018-01 is already loaded from a
separate monthly pull) keeps its new months and only drops the overlapping one, rather than being
skipped wholesale.

    python scripts/load_bts.py                   # reads data/raw/bts/**/*.csv, all at once
    python scripts/load_bts.py --limit 20         # process at most 20 NEW files, then stop -
                                                   # safe to re-run repeatedly to resume; it skips
                                                   # whatever's already in the output file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.config import resolve  # noqa: E402
from ahis.data import airports  # noqa: E402

USECOLS = [
    "YEAR", "MONTH", "ORIGIN", "ORIGIN_STATE_ABR",
    "ARR_DEL15", "CANCELLED", "CANCELLATION_CODE",
    "CARRIER_DELAY", "WEATHER_DELAY", "NAS_DELAY", "SECURITY_DELAY", "LATE_AIRCRAFT_DELAY",
]

# BTS serves two different header styles for the same fields, depending on download path:
#   - a custom field-selection download (DL_SelectFields.aspx, no "Prezipped File") names columns
#     ALL_CAPS_WITH_UNDERSCORES, e.g. ORIGIN_STATE_ABR, ARR_DEL15.
#   - the "Prezipped File" checkbox ignores your field selection and serves BTS's full ~110-column
#     pre-built file instead, named CamelCase with no underscores AND sometimes a different word
#     entirely (OriginState, not OriginStateAbr) - e.g. ArrDel15, Cancelled, CancellationCode,
#     CarrierDelay. It's also still scoped to one Year+Month, same as a normal download -
#     "prezipped" just means pre-built on BTS's end, not a bigger date range (confirmed 2026-10-19).
# Case/underscore differences alone aren't enough to match reliably (OriginState normalizes to
# ORIGINSTATE, not the ORIGIN_STATE_ABR we use as canonical), so this is an explicit alias table,
# covering both header styles actually seen, not a normalization rule.
def _normalize(name: str) -> str:
    return name.strip().strip('"').upper().replace("_", "").replace(" ", "")


_ALIASES = {_normalize(c): c for c in USECOLS}
_ALIASES.update({
    _normalize(k): v for k, v in {
        "OriginState": "ORIGIN_STATE_ABR",
        "ArrDel15": "ARR_DEL15",
        "CancellationCode": "CANCELLATION_CODE",
        "CarrierDelay": "CARRIER_DELAY",
        "WeatherDelay": "WEATHER_DELAY",
        "NASDelay": "NAS_DELAY",
        "SecurityDelay": "SECURITY_DELAY",
        "LateAircraftDelay": "LATE_AIRCRAFT_DELAY",
    }.items()
})


def _months_in_file(f: Path, nrows: int | None = None) -> tuple[list[str], dict[str, str] | None]:
    """Peek a file's YEAR/MONTH values. With nrows set (e.g. 1), this is a cheap partial read -
    good enough to decide whether a whole file can be skipped without paying for a full parse."""
    header = list(pd.read_csv(f, nrows=0).columns)
    rename_map = {c: _ALIASES[_normalize(c)] for c in header if _normalize(c) in _ALIASES}
    missing = set(USECOLS) - set(rename_map.values())
    if missing:
        sys.exit(f"{f.name}: missing expected BTS columns {missing} (after case/underscore "
                  "normalization) - did the field selection change?")
    df = pd.read_csv(f, usecols=list(rename_map.keys()), nrows=nrows).rename(columns=rename_map)
    ym = df["YEAR"].astype(int).astype(str) + "-" + df["MONTH"].astype(int).astype(str).str.zfill(2)
    return sorted(ym.unique()), (rename_map if nrows is None else None)


def load_new(raw_dir: Path, known_months: set[str], limit: int | None) -> tuple[pd.DataFrame, int, int]:
    """Process files not fully covered by known_months, up to `limit` of them. Returns
    (new_rows_df, n_files_processed, n_files_remaining_after_this_run)."""
    # Recursive: macOS Finder's "unzip" extracts each download into its own subfolder
    # (e.g. data/raw/bts/On_Time_..._2020_12/On_Time_..._2020_12.csv), it doesn't dump the CSV
    # straight into raw_dir - so a flat glob misses almost everything. rglob catches both that
    # layout and a flat one.
    files = sorted(raw_dir.rglob("*.csv"))
    if not files:
        sys.exit(f"No *.csv files found under {raw_dir} (unzip the BTS downloads there first)")

    frames = []
    seen_months = dict.fromkeys(known_months, "(already in output file)")
    processed = 0
    skipped_fully_covered = 0
    pending: list[Path] = []
    for f in files:
        # Cheap peek (nrows=1) to see if this file's month is already covered, before paying for
        # a full parse of a 40-500MB file.
        peek_months, _ = _months_in_file(f, nrows=1)
        if all(m in seen_months for m in peek_months):
            skipped_fully_covered += 1
            continue
        pending.append(f)

    todo = pending if limit is None else pending[:limit]
    remaining_after = max(0, len(pending) - len(todo))

    for f in todo:
        header = list(pd.read_csv(f, nrows=0).columns)
        rename_map = {c: _ALIASES[_normalize(c)] for c in header if _normalize(c) in _ALIASES}
        df = pd.read_csv(f, usecols=list(rename_map.keys())).rename(columns=rename_map)

        ym = df["YEAR"].astype(int).astype(str) + "-" + df["MONTH"].astype(int).astype(str).str.zfill(2)
        months_in_file = sorted(ym.unique())
        print(f"{f.name:30s} {len(df):7d} flights, year/month: {', '.join(months_in_file)}")

        # Dedup at the MONTH level (not file level, not row level). Row-level dedup is unsafe:
        # individual flights have no unique identifier in our column selection, so two different
        # on-time flights from the same airport are indistinguishable. File-level dedup is too
        # blunt: it would skip an entire yearly file just because one of its months overlaps an
        # earlier monthly pull. So: keep only the rows whose month hasn't been loaded before,
        # whichever file they came from.
        new_mask = ~ym.isin(seen_months)
        dropped = sorted(set(ym[~new_mask]))
        if dropped:
            print(f"  Dropping already-loaded month(s) from this file: "
                  f"{', '.join(f'{m} (from {seen_months[m]})' for m in dropped)}")
        kept = df[new_mask]
        if kept.empty:
            continue
        for m in sorted(set(ym[new_mask])):
            seen_months[m] = f.name
        frames.append(kept)
        processed += 1

    if skipped_fully_covered:
        print(f"Skipped {skipped_fully_covered} file(s) already fully covered by earlier runs.")

    new_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=USECOLS)
    return new_df, processed, remaining_after


def aggregate_region_month(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month"] = df["YEAR"].astype(int).astype(str) + "-" + df["MONTH"].astype(int).astype(str).str.zfill(2)
    df["region"] = df["ORIGIN"].apply(airports.faa_region)

    cancelled = df["CANCELLED"].fillna(0) > 0
    arr_del15 = df["ARR_DEL15"].fillna(0) > 0
    # Delay-minute columns are NaN for on-time/non-delayed flights (BTS convention, not missing
    # data) - mean over non-null rows gives "average minutes attributed to this cause, among
    # flights where it applied," which is the standard way this field is used.
    g = df.groupby(["region", "month"])
    out = pd.DataFrame({
        "n_flights": g.size(),
        "pct_cancelled": cancelled.groupby([df["region"], df["month"]]).mean(),
        "pct_arr_del15": arr_del15.groupby([df["region"], df["month"]]).mean(),
        "mean_carrier_delay_min": g["CARRIER_DELAY"].mean(),
        "mean_weather_delay_min": g["WEATHER_DELAY"].mean(),
        "mean_nas_delay_min": g["NAS_DELAY"].mean(),
        "mean_security_delay_min": g["SECURITY_DELAY"].mean(),
        "mean_late_aircraft_delay_min": g["LATE_AIRCRAFT_DELAY"].mean(),
    })
    return out.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default="data/raw/bts")
    ap.add_argument("--out", default="data/processed/bts_region_month.csv")
    ap.add_argument("--limit", type=int, default=None,
                     help="Process at most N not-yet-loaded files this run, then stop (the script "
                          "is resumable: re-run it to pick up where it left off). With ~100 large "
                          "monthly files this keeps each run inside a few minutes instead of "
                          "trying to parse everything in one go.")
    a = ap.parse_args()

    raw_dir = resolve(a.raw_dir)
    out_path = resolve(a.out)

    existing = None
    known_months: set[str] = set()
    if out_path.exists():
        existing = pd.read_csv(out_path)
        known_months = set(existing["month"])
        print(f"Found existing {out_path} with {len(known_months)} month(s) already loaded - "
              "resuming from there.")

    new_df, n_processed, n_remaining = load_new(raw_dir, known_months, a.limit)

    if len(new_df) == 0 and n_processed == 0:
        print("\nNothing new to load - every file found is already covered by the output file.")
        if n_remaining:
            print(f"({n_remaining} file(s) still pending behind --limit, if that's non-zero.)")
        return

    new_agg = aggregate_region_month(new_df)
    out = pd.concat([existing, new_agg], ignore_index=True) if existing is not None else new_agg
    out = out.sort_values(["region", "month"]).reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"\nProcessed {n_processed} new file(s) this run. Wrote {out_path}: "
          f"{len(out)} region-months total, {out['region'].nunique()} regions, "
          f"{out['month'].nunique()} distinct month(s) covered so far.")
    if n_remaining:
        print(f"{n_remaining} more file(s) still waiting (hit --limit={a.limit}) - "
              "re-run the same command to continue.")
    months_have = set(out["month"])
    expected = {f"{y}-{m:02d}" for y in range(2018, 2026) for m in range(1, 13)} | \
        {f"2026-{m:02d}" for m in range(1, 6)}
    missing = sorted(expected - months_have)
    if missing:
        print(f"Still missing from 2018-01..2026-05 ({len(missing)} month(s)): {', '.join(missing)}")
    else:
        print("Full 2018-01..2026-05 range is covered.")


if __name__ == "__main__":
    main()
