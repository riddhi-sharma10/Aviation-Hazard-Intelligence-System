# Manya's work log (P1: labeller and trend tables)

Branch: `p1-labeller`. Plan: `docs/PHASE2_3_PLAN.md`. Decision record: D-17 in `docs/decisions.md`.

## Phase 2

### Status (2026-10-27): P1 deliverables finished, branch pushed, files shared and downloaded
| Step | What | State |
|---|---|---|
| Setup | Moved the four shared CSVs into `data/interim/` and `data/processed/` (gitignored, kept out of git by choice; shared via Drive) | done |
| 1 | `scripts/label_corpus.py`: out-of-fold TF-IDF labelling of all usable ASRS reports, narrative only | done (full run, 51,319 reports) |
| 2 | `data/processed/labels/labels_long.csv` (acn, month, region, split, axis, label, prob, predicted) | done (960,978 rows, about 67 MB, gitignored) |
| 3 | `data/processed/labels/region_month_shares.csv` (n_reports, `cf_share_*`, `hf_share_*`, and the human-coded `gold_cf_share_*`, `gold_hf_share_*`) | done (722 region-months, 61 columns) |
| 4 | F1 check: out-of-fold train F1 vs held-out F1, written to `docs/results/phase2_labelling_check.md` | done, no sign of leakage (see below) |
| 5 | Trend table and plots (`scripts/trend_report.py` -> `docs/results/phase2_trends.md`) | done (`docs/results/phase2_trends.md` and 2 figures) |
| 6 | Unit tests (`tests/test_labelling.py`, 10 tests; suite is 75 passed) | done |
| - | Stub files for P2 and P3 (`scripts/make_label_stubs.py` -> `*_STUB.csv`, fake values, real columns) | done, used for early coding only, then deleted (real files are done) |

### What the full run did
1. Read `asrs_clean.csv`, kept reports with a month and a narrative (51,319): train 32,308, val 4,591, test 14,420.
2. Cross-fitted the train period: 5 contiguous blocks of whole months, each labelled by a TF-IDF model fitted on the other four. Val and test were labelled by a model fitted on all of train (6 fits, 2 to 3 minutes each).
3. Fitted one more all-train model and scored train in-sample, only to show the inflation cross-fitting avoids.
4. Wrote the two label files and the F1 check.

### Output files
| File | What it is | Size | In git? |
|---|---|---|---|
| `data/processed/labels/labels_long.csv` | 960,978 rows, one per (report, axis, label), 51,319 reports | about 67 MB | no (gitignored) |
| `data/processed/labels/region_month_shares.csv` | 722 region-months x 61 columns (`n_reports`, `cf_share_*`, `hf_share_*`, `gold_cf_share_*`, `gold_hf_share_*`) | about 0.6 MB | no (gitignored) |
| `labels_long_STUB.csv`, `region_month_shares_STUB.csv` (same folder) | fake values, real columns. Deleted from the folder, never committed; `python scripts/make_label_stubs.py` regenerates them | small | no |
| `docs/results/phase2_labelling_check.md` | out-of-fold F1 check (micro and macro) | small | yes |
| `docs/results/phase2_trends.md` and `figures/phase2_*.png` | trend tables and plots | small | yes |

### Files to share through Google Drive (not in git)
Share these two with Mehak (P2) and Riddhi (P3). They must put them at the same paths inside their repo:
1. `data/processed/labels/labels_long.csv` (about 67 MB, zip it) is needed by Mehak for the knowledge graph.
2. `data/processed/labels/region_month_shares.csv` (about 0.6 MB) is needed by Riddhi for Model B and the A++ control.

Riddhi also needs the four files from Parth (`asrs_clean.csv`, `weather_region_month.csv`, `bts_region_month.csv`, `sparsity_series.csv`). Mehak only needs `labels_long.csv`. No CSV goes to GitHub. The stub files are gitignored too: regenerate them with `python scripts/make_label_stubs.py`, or send them over Drive if someone needs to code before the real files arrive.

### Design choices (details in D-17)
- Cross-fitting, because labelling train reports with a model trained on them would give the predictor a fake change in signal at the train/val boundary.
- Contiguous month blocks, never splitting a month, balanced by report count.
- Decision thresholds are tuned on the val split only, which is never in a fit set.
- Region = `faa_region(airport)` for resolved airports, "Other" otherwise (same pooling as the sparsity series). The share file keeps only the forecasting date range, resolved airports and named regions, so it matches the series P3 builds.
- A label row is kept in the long file if prob >= 0.05 or it was predicted. Shares are computed from the dense probabilities, not from the truncated long file.
- Input is the narrative only, never the synopsis or the ACN. No LLM calls (D-15).

### Result: F1 check (micro F1 against human ASRS codes)
| slice | anomaly | contributing_factor | primary_problem | human_factor |
|---|---|---|---|---|
| train, out-of-fold (what the predictor sees) | 0.789 | 0.691 | 0.614 | 0.500 |
| train, in-sample (what we avoided) | 0.919 | 0.898 | 0.896 | 0.797 |
| test, 2024+ (14,420 reports) | 0.765 | 0.688 | 0.676 | 0.496 |
| test, the 500-report eval set | 0.760 | 0.684 | 0.692 | 0.529 |

Macro F1 (labels with gold support), same slices: out-of-fold 0.621 / 0.387 / 0.244 / 0.412, in-sample 0.844 / 0.827 / 0.757 / 0.832, test 0.646 / 0.357 / 0.271 / 0.384, eval set 0.634 / 0.390 / 0.413 / 0.436.

The out-of-fold row sits with the held-out rows, not the in-sample row, so there is no sign of leakage. The eval-set row reproduces the Phase 1 TF-IDF table (0.760 / 0.685 / 0.692 / 0.530). Full table with macro F1: `docs/results/phase2_labelling_check.md`.

Things P2 and P3 should know:
- `region_month_shares.csv` has 722 of 909 possible region-months. Missing ones had no resolved-airport report, so the share is undefined, not zero. Alaskan and Central are thin.
- Report volume per category dropped sharply from 2020 and recovered only partly (see `docs/results/phase2_trends.md`), so a trend in raw counts is partly a filing-volume change.

### Done since the run (2026-10-27)
- Branch `p1-labeller` pushed to GitHub (one commit, `07759ad`, no CSV in it). Pull request into `main` not opened yet.
- `labels_long.csv` shared with Mehak and `region_month_shares.csv` with Riddhi over Google Drive. Both have downloaded them. Still to hear back: that each can read them without problems.
- Stub files deleted from the folder, since the real files exist.

### Next
1. Open the pull request into `main` (link: github.com/riddhi-sharma10/Aviation-Hazard-Intelligence-System/pull/new/p1-labeller) when the team is ready to merge.
2. Get a short confirmation from Mehak and Riddhi that the files load (the plan's "done when").
3. Help with tests, trend plots and review in days 7 to 9.

Also done: labelling settings (`n_folds`, `min_prob`, output folder) moved into a `labelling:` section of `configs/project.yaml`, same values, so the results are unchanged.
