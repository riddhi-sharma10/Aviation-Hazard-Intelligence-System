# Phase 0 checklist

Goal: by the freeze date, know whether the plan is feasible and have the infrastructure to start Phase 1 without rework.
Tick items when done. "Kit" means already written and tested on fake data; it still needs a real-data run.

## A. Data (needs humans, cannot be automated)
- [x] Download ASRS 100-row test export, run the loader, fix the loader if the real format differs. (`docs/data_download_guide.md`)
  Done 2026-09-24: pulled Jan-Feb 2018 (944 ACNs) from the real dbol.html tool. Loader worked with
  no code changes - confirmed the two-header-row layout, `;`-style multi-value coded fields, and
  that ZZZ means unidentified airport. See `docs/decisions.md` for findings.
- [ ] Download full ASRS 2018-2025 in date slices under the 10k cap.
- [ ] Look at `asrs_clean_value_counts.md`; edit `configs/taxonomy_v1.yaml` to match real values; mark it frozen.
- [ ] NOAA weather downloaded and aggregated to airport-month.
- [ ] Traffic downloaded and aggregated to airport-month.
- [ ] Airport-code crosswalk across ASRS / NOAA / BTS (D-9).

## B. Go / no-go
- [x] Pilot run: 2-month real pull (944 ACNs) loaded and sparsity-checked 2026-10-13. Verdict NO-GO as
  expected (only 2 months, need 12+ for the trailing window) - this was a loader/taxonomy smoke test,
  not a real feasibility signal. See `data/processed/sparsity_report_pilot.md`.
- [ ] Run `scripts/sparsity_report.py` on the FULL 2018-2025 pull once downloaded. This is the real verdict.
- [ ] If NO-GO: pick the scope reduction (fewer categories, pooled airports, more years) and write down why.
- [ ] Measure the real ASRS filing lag and update `asrs_filing_lag_months` (D-8).

## C. Infrastructure (kit - written and unit tested)
- [x] ASRS loader for both header layouts, dedupe on ACN, export-cap warning
- [x] Taxonomy canonicalisation and hazard-category mapping (draft labels)
- [x] Elevated-month target with a no-future-leakage test
- [x] Sparsity / feasibility report with GO / NO-GO thresholds
- [x] Metrics (multi-label F1, bootstrap CIs, paired bootstrap, PR-AUC, Brier) and time-ordered splits
- [x] Cost estimator that refuses to run without real prices
- [x] Extraction record JSON Schema, example record, validator

## D. Decisions to close (`docs/decisions.md`)
- [ ] D-1 deadlines and owners
- [ ] D-5 LLM provider, model, prices, budget cap; then a 200-report pilot
- [ ] D-7 read the four prior-art items
- [ ] D-4 / D-6 / D-8 confirm or override the proposals

## E. Freeze
- [ ] Extraction schema v1.0 frozen (by Oct 14)
- [ ] Taxonomy v1 frozen (by Oct 14)
- [ ] `python -m pytest -q` passes on everyone's machine
