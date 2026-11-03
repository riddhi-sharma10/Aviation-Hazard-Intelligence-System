# Phase 0 checklist

Goal: by the freeze date, know whether the plan is feasible and have the infrastructure to start Phase 1 without rework.
Tick items when done. "Kit" means already written and tested on fake data; it still needs a real-data run.

## A. Data (needs humans, cannot be automated)
- [x] Download ASRS 100-row test export, run the loader, fix the loader if the real format differs. (`docs/data_download_guide.md`)
  Done 2026-09-24: pulled Jan-Feb 2018 (944 ACNs) from the real dbol.html tool. Loader worked with
  no code changes - confirmed the two-header-row layout, `;`-style multi-value coded fields, and
  that ZZZ means unidentified airport. See `docs/decisions.md` for findings.
- [x] Download full ASRS 2018-2025 in date slices under the 5k cap (done 2026-10-19 by Parth,
  plus bonus 2017 and partial 2026 through 2026-07).
- [x] Look at `asrs_clean_value_counts.md`; edit `configs/taxonomy_v1.yaml` to match real values; mark it frozen.
  Done 2026-10-19: fixed 3 real bugs (ATC Issue singular/plural, Procedure label, Non Weather
  hyphen) + added 5 missing primary_problem labels. Status: FROZEN. See D-7b.
- [x] NOAA weather downloaded and aggregated to region-month. Done 2026-10-19: pulled
  programmatically (unlike ASRS - no popup block) via the IEM ASOS daily-summary API, one
  representative station per FAA region, full 2018-2026 range. `scripts/load_weather.py`. This
  is a Phase-0 prototype (1 station/region) - extend to multi-station averages before Phase 3.
- [x] Traffic downloaded and aggregated to region-month. Done 2026-10-20: Parth pulled 104 monthly
  BTS files total (2018-01 .. 2026-07, mix of custom field-selection and "Prezipped File" downloads -
  investigated and confirmed Prezipped is NOT a full-year shortcut, just a different column-naming
  schema; see D-9). `scripts/load_bts.py` now handles both download formats via an alias table,
  recursively finds files under per-zip subfolders (macOS Finder's auto-extract layout), and is
  resumable/checkpointed (`--limit N`, safe to re-run) to work around per-call time limits.
  **Full 2018-01..2026-05 range is covered** (plus bonus 2026-06/07): 1030 region-months, 10
  regions, 103 distinct months in `data/processed/bts_region_month.csv`. No gaps remain.
- [~] Airport-code crosswalk across ASRS / NOAA / BTS (D-9). Region-level crosswalk done
  (`airports.faa_region()`), and now proven against all three sources (ASRS, NOAA, and BTS's
  `ORIGIN` field all resolve through it) across the full real BTS pull, not just one test month.
  Full per-airport crosswalk is still open but no longer blocked on BTS data existing.

## B. Go / no-go
- [x] Pilot run: 2-month real pull (944 ACNs) loaded and sparsity-checked 2026-10-13. Verdict NO-GO as
  expected (only 2 months, need 12+ for the trailing window) - this was a loader/taxonomy smoke test,
  not a real feasibility signal. See `data/processed/sparsity_report_pilot.md`.
- [x] Run `scripts/sparsity_report.py` on the FULL 2018-2025 pull once downloaded. This is the real verdict.
  Done 2026-10-19: first run NO-GO at airport granularity, 1/600 series viable.
- [x] If NO-GO: pick the scope reduction (fewer categories, pooled airports, more years) and write down why.
  Done 2026-10-19: FAA-region pooling + top-5 categories + extended range to 2026-05 + rescaled
  thresholds. Final verdict: **GO** (first run: 17 viable series, 118 test positives; after the
  D-7b taxonomy fixes: 21 viable series, 7 regions, 143 test positives). See D-2e and D-7b
  in `docs/decisions.md`.
- [x] Measure the real ASRS filing lag and update `asrs_filing_lag_months` (D-8). Done 2026-10-19:
  no submission-date field exists in the export, so measured empirically from count ramp-down
  near the download date - real lag is ~5-6 months, not the 1-month placeholder. Updated to 6.

## C. Infrastructure (kit - written and unit tested)
- [x] ASRS loader for both header layouts, dedupe on ACN, export-cap warning
- [x] Taxonomy canonicalisation and hazard-category mapping (draft labels)
- [x] Elevated-month target with a no-future-leakage test
- [x] Sparsity / feasibility report with GO / NO-GO thresholds
- [x] Metrics (multi-label F1, bootstrap CIs, paired bootstrap, PR-AUC, Brier) and time-ordered splits
- [x] Cost estimator that refuses to run without real prices
- [x] Extraction record JSON Schema, example record, validator

## D. Decisions to close (`docs/decisions.md`)
- [x] D-1 deadlines and owners - partially: freeze dates done (late but done); new Oct 24 target
  set; role-to-person mapping still needs the team (not guessable from here).
- [x] D-2 / D-3 / D-4 / D-6 confirmed/decided 2026-10-19, with the region/category overrides from D-2e folded in.
- [~] D-5 LLM provider, model, prices, budget cap DECIDED; `scripts/run_extraction_pilot.py` now
  exists and defaults to the free Gemini tier (no cost) - Claude Haiku 5.5 still available via
  `--provider anthropic` for real money. Either way, actually running the 200-report pilot still
  needs Parth to get an API key and run it himself (not possible from this session).
- [x] D-7 prior-art reads CLOSED 2026-10-19 - turned out to be one real unread paper (RACI = the
  Ren/Zhang/Jia paper, not a separate item), not four; three of the four "backlog" items were never
  real. See D-7 for the correction.
- [x] D-8 filing lag measured and decided 2026-10-19.
- [x] D-9 BTS acquisition closed 2026-10-20: Prezipped File shortcut investigated and ruled out;
  both download-path column schemas reconciled in the loader; all 104 monthly files loaded (the 7
  gap-fill months were downloaded 2026-10-20); full 2018-01..2026-05 range covered, no gaps.

## E. Freeze
- [x] Extraction schema v1.0 frozen - done 2026-10-19 (schema has no hardcoded label enums, so
  the taxonomy fixes in D-7b don't affect it; example record still validates).
- [x] Taxonomy v1 frozen - done 2026-10-19 (see D-7b)
- [x] `python -m pytest -q` passes on everyone's machine - 37/37 passing, re-confirmed 2026-10-20
  after the full BTS load.
