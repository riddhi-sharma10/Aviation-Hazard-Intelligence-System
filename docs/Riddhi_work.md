# Riddhi's work plan (P3: Predictor, Phase 3)

Branch: `p3-predictor`. Source plan: `docs/PHASE2_3_PLAN.md` (section P3). Record every decision in `docs/decisions.md` (next free ID after D-17) with reason and date.

**Goal:** forecast whether an FAA-region x category month is *elevated*, and answer one question honestly: **does Model B (text-classifier shares) beat A+ (raw ASRS counts)?** B vs A alone proves nothing.

**Rules that apply to every phase:** no future leakage (D-8), rolling-origin backtests only, no LLM calls (D-15), no numbers from synthetic data, do not change `elevated_flags` (D-4), `python -m pytest -q` passes before every commit, report negative results as plainly as positive ones.

## Inputs

| File | From | Used for |
|---|---|---|
| `data/interim/asrs_clean.csv` | Parth (Drive) | raw ASRS counts (A+), gold shares if rebuilt |
| `data/processed/weather_region_month.csv` | Parth | Model A |
| `data/processed/bts_region_month.csv` | Parth | Model A |
| `data/processed/sparsity_series.csv` | Parth | list of viable series |
| `data/processed/labels/region_month_shares.csv` | Manya (Drive) | A++ (`gold_*`) and B (`cf_share_*`, `hf_share_*`) |

Reuse: `ahis.forecasting.target.elevated_flags`, `ahis.forecasting.sparsity.monthly_counts`, `ahis.eval.splits.rolling_origin`, `ahis.eval.metrics` (`pr_auc`, `brier`, `paired_bootstrap_diff`, `bootstrap_ci`), `ahis.data.airports.faa_region`. Config under `forecasting:` and `splits:` in `configs/project.yaml` (categories, window 12, k_sd 1.0, lags 1 and 6). Add any new settings in a new `predictor:` section at the bottom, not in existing ones.

---

## Phase 0 - Setup and data check (Day 1)

- [x] `git fetch` shows local `main` == `origin/main` (ae63ec3), branch `p3-predictor` created. Venv skipped on purpose: packages installed in the global Python.
- [x] (original step:) `git pull origin main`, create branch `p3-predictor`, activate venv, `pip install pandas numpy scikit-learn PyYAML jsonschema pytest`.
- [x] Put the four Parth files and Manya's `region_month_shares.csv` at the paths above. `python -m pytest -q` should pass (96 passed on 2026-10-28; needed `pip install jsonschema` first).
- [x] Read (done 2026-10-28): `CLAUDE.md`, the end of `docs/decisions.md` (D-4, D-8, D-17), `src/ahis/forecasting/target.py`, `sparsity.py`, `src/ahis/eval/splits.py`.
- [x] Inspect the real column names of the weather, BTS, sparsity-series and shares files. Write them down in this file under "Data notes" (the plan assumes region/month keys; confirm the exact names and the month format).
- [x] Message Manya: `region_month_shares.csv` loads fine on my machine (722 x 61). (Sent.)

Done when: all files load, the viable series list is printed, and the series count was reproduced by re-running `sparsity_report.py` (21 series, 143 positives).

## Phase 1 - Dataset and target (Day 1-2)

File: `src/ahis/forecasting/dataset.py` (new). Test: `tests/test_dataset.py`.

- [x] Build monthly counts per (region, category) on a complete month grid (`monthly_counts`, `complete_month_grid`); a month with no reports is 0.
- [x] Compute the target with `elevated_flags(window=12, k_sd=1.0, min_trailing_mean=1.0)` per series. Drop rows where the target is NaN (undefined), never fill them.
- [x] Keep only the viable series from `sparsity_series.csv`.
- [x] Output a tidy frame: one row per (region, category, month t) with `target`.
- [x] Print the base rate per series and pooled. Check it against the sparsity report (143 for all 21 viable series; 109 over the 16 series kept after D-19).
- [x] Tests: NaN target rows are dropped; the grid has no gaps; target for month t does not change if the counts for t+1 onward are altered.

Done when: the dataset builds from real data and the positive counts match the sparsity report.

**Result (2026-10-28):** `scripts/build_dataset.py` builds 1,779 rows over 21 viable series (7 regions), 333 elevated
months (pooled base rate 0.187; test period from 2024-01: 602 months, 143 positives, test base rate 0.238). The viable
series and the 143 test positives match `sparsity_series.csv` exactly. Per-series base rates run 0.12 to 0.25.
Per-series check against `sparsity_series.csv` (defined months, elevated months, test months, test positives) all
match; no NaN or duplicate rows. `tests/test_dataset.py` has 7 tests, including the trailing-mean-below-1.0 rule
(checked to fail when the rule is removed) and `build_counts` (region pooling, empty months, unresolved airports,
multi-category reports, out-of-range months). Full suite: 103 passed.
Output goes to `data/processed/forecast/dataset.csv` (gitignored). `Other` is in this dataset (5 series, 34 test
positives); the Alaskan/Other question was decided in D-19 (both dropped from the comparison).

## Phase 2 - Features and the leakage test (Day 2-4)

File: `src/ahis/forecasting/features.py` (new). Test: `tests/test_features_leakage.py`.

Lag rules (D-8): weather and traffic use data up to **t-1**; anything from ASRS uses data up to **t-1-6**; seasonality is month-of-year as sin/cos.

- [x] **Group A:** weather and traffic columns shifted by `weather_traffic_lag_months`, plus `sin_month`, `cos_month`. Decide how to handle missing values (impute with train-fold median, or leave to HistGradientBoosting) and record it.
- [x] **Group A+ extra:** raw ASRS counts for the same series, lagged by 7 months (t-1-6): lag value plus a few rolling means (e.g. 3 and 12 months ending at t-7). Consider also the region's total report count as a volume control.
- [x] **Group A++ extra:** `gold_cf_share_*` and `gold_hf_share_*`, shifted by the same ASRS lag. Shares are undefined (not zero) for missing region-months: keep them as NaN plus a missing flag, and record how you handle it.
- [x] **Group B extra:** `cf_share_*` and `hf_share_*`, same lag, same missing-value handling as A++. A++ and B must be handled **identically** so the comparison is fair.
- [x] Return named feature groups (`FEATURE_GROUPS = {"A": [...], "A+": [...], "A++": [...], "B": [...]}`) with A+ = A + extra, B = A+ + text shares, A++ = A+ + gold shares, all on the **same rows**.
- [x] **Leakage test (required):** for a random sample of rows, recompute the features after replacing all inputs dated t-6 or later (ASRS) / t or later (weather, traffic) with garbage. Features for month t must not change. The test must fail if a shift is removed.
- [x] Test that every group in A+ is a superset of A, and B and A++ are supersets of A+.
- [x] Note for the write-up: the train-period `cf_share_*` are cross-fitted (D-17), so the predictor sees honest out-of-fold values everywhere.

Done when: the leakage test passes, fails when a lag is deliberately broken, and the four groups build.

**Result (2026-11-03):** `src/ahis/forecasting/features.py`, `scripts/build_features.py`, `tests/test_features_leakage.py` (6 tests),
and a `predictor:` section in `configs/project.yaml` (D-19 region exclusion, paths, count windows). Decisions in D-20.
- Rows: 1,334 over 16 series in 6 regions (same rows for A, A+, A++ and B). Group sizes: A 18, A+ 23, A++ 53, B 53 features.
- Windows for raw counts are 3 and 6 months (not 12): a 12-month window ending at t-7 would be undefined for the first rows
  because the data starts in 2018-01. A and A+ have no NaN. A++ and B have NaN in 11 rows (undefined lagged shares), flagged
  by `shares_missing` and left for the model pipeline to impute on the training fold.
- Leakage: the test replaces forbidden inputs with garbage and requires every feature row up to t to stay the same. It also
  proves it can fail: it flags same-month weather, a forgotten filing lag, and a lag off by one. The same check passed on the
  real inputs for t = 2020-06, 2022-03, 2024-02 and 2025-06. Full suite: 109 passed.
- Watch for the write-up: median region-month has only 6 reports (max 57), so the label shares are noisy.


## Phase 3 - Models and backtest harness (Day 3-6)

Files: `src/ahis/forecasting/models.py`, `src/ahis/forecasting/backtest.py`, `scripts/run_forecast.py`. Tests: `tests/test_backtest.py`.

- [x] Models: logistic regression inside a pipeline (impute, scale, fit) and `HistGradientBoostingClassifier`. Fit imputers and scalers on the training fold only.
- [x] Choose model settings (regularisation, tree depth) using **earlier folds / the val period only**, not the test period. Record the grid and the choice.
- [x] Backtest with `rolling_origin(months, initial_train, horizon=1, step=1, embargo=...)`. Use the `splits:` dates as the guide: initial training up to 2022-12, tune on 2023, report on 2024+. Choose the embargo so a training label whose 12-month window or ASRS lag overlaps the test month is left out; justify the number and record it.
- [x] Use the **same rows and same folds for A, A+, A++ and B** (drop a row from all four if any group cannot be built).
- [x] Collect out-of-sample probabilities per (series, month) and save them to `data/processed/forecast/predictions.csv` (gitignored).
- [x] Metrics: PR-AUC, ROC-AUC, Brier, **with the base rate printed beside them**. Pooled over series and per category/region. Add a trivial baseline ("same as last month's target" and the always-base-rate predictor) so the numbers have context.
- [x] Test: no test month is ever in its training months; `assert_time_ordered` holds in every fold; a model fitted on shuffled labels scores about the base rate.
- [x] `scripts/run_forecast.py` with flags `--k-sd`, `--model {logreg,hgb}`, `--embargo`, `--out-dir`; defaults come from config.

Done when: one command reproduces the A / A+ / A++ results table for both models.

**Result (2026-11-03):** `models.py`, `backtest.py`, `run.py`, `scripts/run_forecast.py`, `tests/test_backtest.py` (17 tests), config
`predictor.embargo_months/seed/n_boot/models`, decisions D-21 and D-22. Output: `docs/results/phase3_backtest.md`, produced by
`python scripts/run_forecast.py --include-b` (A, A+, A++ and B, logreg and hgb). The intervals are a bootstrap over whole test
months (D-22, written before B was run). The script's logic lives in `run.py` and is tested end to end on a synthetic frame
(synthetic data is used for testing only; every number below is from the real data).
Test period 2024-01..2026-05: 457 rows, 109 positives, base rate 0.239.

| model | group | PR-AUC [95% CI] | ROC-AUC [95% CI] | Brier [95% CI] |
|---|---|---|---|---|
| logreg | A | 0.246 [0.194, 0.339] | 0.504 [0.421, 0.587] | 0.187 [0.157, 0.218] |
| logreg | A+ | 0.286 [0.209, 0.394] | 0.555 [0.478, 0.638] | 0.184 [0.158, 0.210] |
| logreg | A++ | 0.258 [0.196, 0.354] | 0.526 [0.452, 0.597] | 0.185 [0.159, 0.214] |
| logreg | B | 0.254 [0.184, 0.338] | 0.502 [0.418, 0.589] | 0.186 [0.159, 0.213] |
| hgb | A | 0.273 [0.222, 0.350] | 0.560 [0.513, 0.610] | 0.185 [0.157, 0.214] |
| hgb | A+ | 0.264 [0.208, 0.348] | 0.543 [0.472, 0.613] | 0.187 [0.159, 0.217] |
| hgb | A++ | 0.271 [0.201, 0.390] | 0.561 [0.480, 0.645] | 0.184 [0.159, 0.211] |
| hgb | B | 0.261 [0.189, 0.353] | 0.526 [0.441, 0.601] | 0.186 [0.161, 0.214] |
| baseline: global train base rate | | 0.219 [0.176, 0.275] | 0.463 [0.402, 0.528] | 0.190 [0.158, 0.222] |

Plain reading: every model is only a little above the 0.239 base rate, and every interval is wide and overlaps the others and
the baseline, so these pooled numbers do not separate any model from any other. B is not visibly better than A+ (logreg 0.254 vs
0.286, hgb 0.261 vs 0.264 PR-AUC), but this is not the paired test: that is Phase 4 and it is the comparison that counts.

## Phase 4 - Comparison tests: B vs A+ and B vs A++ (Day 7-9)

File: `src/ahis/forecasting/compare.py`. Test: `tests/test_compare.py`.

- [x] Plug in Model B once Manya's real shares are loaded (the pipeline should already work with A++ on gold shares).
- [x] Per-test-month (or per series-month) score vectors for each model, then a paired bootstrap for **B vs A+** (headline) and **B vs A++**. Also report A+ vs A for context. (Deviation from the plan, decided in D-22: not `ahis.eval.metrics.paired_bootstrap_diff`, which resamples single rows, but a bootstrap over whole test months of the difference of the pooled metric, because series in the same month are not independent.)
- [x] Choose the unit of resampling and justify it: PR-AUC per test month is very noisy with rare positives, so consider per-series-month Brier / log-loss differences for the paired test and PR-AUC on the pooled set with a block bootstrap by month. Record the choice before looking at the result.
- [x] Report mean difference, 95% CI and p-value. Read the interval, not only the p-value.
- [x] Tests: identical score vectors give difference 0; a model with injected signal beats a null model in the test harness (use synthetic data for **testing only**, never for reported numbers).

Done when: the B vs A+ table exists for both models.

**Result (2026-11-03):** `src/ahis/forecasting/compare.py`, `scripts/run_paired_tests.py`, `tests/test_compare.py` (7 tests), output
`docs/results/phase4_paired_tests.md`, decision D-23. Unit of resampling and primary metric were fixed in D-22 before B was run.

Headline, first model minus second, 29 test months, 95% month-block bootstrap interval (Brier: negative = first is better):

| model | comparison | metric | difference | 95% CI | reading |
|---|---|---|---|---|---|
| logreg | B vs A+ | Brier | +0.0015 | [-0.0074, 0.0109] | no detectable difference |
| logreg | B vs A+ | PR-AUC | -0.0325 | [-0.0911, 0.0181] | no detectable difference |
| hgb | B vs A+ | Brier | -0.0009 | [-0.0075, 0.0060] | no detectable difference |
| hgb | B vs A+ | PR-AUC | -0.0033 | [-0.0585, 0.0398] | no detectable difference |
| logreg | B vs A++ | Brier | +0.0010 | [-0.0033, 0.0049] | no detectable difference |
| hgb | B vs A++ | Brier | +0.0022 | [-0.0038, 0.0092] | no detectable difference |

Plain reading: **B does not beat A+ or A++.** Every one of the 16 comparisons (4 pairs x 2 families x 2 metrics) has an interval that
contains 0. The context rows say the same about the control itself: A+ vs A and A++ vs A+ are also not distinguishable, so in this
data we found no detectable benefit from adding lagged ASRS counts, human-coded shares or classifier shares to weather, traffic and
seasonality. This is a negative result, reported as such. It is not proof of no effect: with 109 positives the Brier intervals are
about +-0.01 wide, so only a gain larger than roughly 0.01 (about 5% of the 0.18 Brier) could have been seen.


## Phase 5 - Sensitivity checks (Day 8-9)

- [x] Repeat everything with `k_sd = 1.5` (target definition changes, so rebuild the dataset and the viable-series check).
- [x] Repeat with the other model family (logreg vs HistGradientBoosting). (Both families are in every table, so this is covered by the main run and each variant.)
- [x] **Other as a separate sensitivity run** (D-19): include its 5 series with the weather columns left out of every model; report apart from the main table.
- [x] Optional: a different embargo (1 month). Dropping thin regions was not run: Alaskan and Central have no viable series, so there is nothing to drop.
- [x] Sensitivity table: for each variant, B vs A+ difference and CI, and whether the conclusion changed.

Done when: the table lists which conclusions hold and which flip.

**Result (2026-11-03):** `scripts/run_sensitivity.py` -> `docs/results/phase5_sensitivity.md`; `run_forecast.py` gained `--include-other` (keeps Other, drops
every `wx_` column); `build_features` gained `exclude_regions` and `drop_prefixes` (2 new tests); decision D-24.

| variant | series | positives | B vs A+ (Brier, first minus second) logreg | hgb | conclusion |
|---|---|---|---|---|---|
| main | 16 | 109 | +0.0015 [-0.0074, 0.0109] | -0.0009 [-0.0075, 0.0060] | no detectable difference |
| k_sd 1.5 | 16 | **62 (below the project minimum of 75)** | -0.0016 [-0.0083, 0.0053] | +0.0013 [-0.0040, 0.0056] | same |
| embargo 1 | 16 | 109 | +0.0005 [-0.0079, 0.0097] | +0.0046 [-0.0007, 0.0103] | same |
| Other in, no weather | 21 | 143 | **+0.0116 [+0.0024, +0.0213]** | +0.0006 [-0.0046, 0.0056] | logreg: B is **worse** than A+; hgb: same |

Plain reading: nowhere did B beat A+. In 15 of the 16 headline cells the conclusion is the same as the main run (no detectable difference).
The one change is the opposite of what the project hoped for: with Other included and no weather, logistic-regression B is worse than A+ on Brier.
A quick check shows that loss is on the six regions' rows (B minus A+ Brier +0.0144 there, +0.0026 on Other's rows), so it is not that Other's own
rows are badly predicted. The cause is not established. One idea, untested: Other has no shares, so its rows carry `shares_missing = 1`, which
in A++ and B acts as an "is Other" marker that A+ lacks. It is one cell out of many with no correction for multiple looks, so do not over-read it either way.
The k_sd 1.5 run has only 62 test positives, below the project minimum, so it is a direction check and not a test.


## Phase 6 - Write-up and wrap-up (Day 10)

- [x] `docs/results/phase3_forecast.md`: main results table (A, A+, A++, B x two models, with base rate), B vs A+ / B vs A++ table, sensitivity table, a short "what this does and does not show" section.
- [x] One-paragraph honest conclusion in `docs/decisions.md`, **whichever way it goes**. "B does not beat A+" is a valid finding. Say the A+ control was kept so the answer is not just "ASRS counts carry the signal". Avoid causal wording.
- [x] State the weather limitation: each region's weather is **one airport's weather standing in for the whole region** (one station per region). Also state that Alaskan and Other were dropped (D-19) and that 16 series is only just above the project minimum of 15.
- [x] Mention limits plainly: few positives, 109 pooled test positives after D-19, region pooling, filing-volume drop from 2020, label noise (text classifier micro F1 about 0.69 on contributing factors, 0.50 on human factors).
- [x] Tick the Phase 3 items in the roadmap / checklist (`ROADMAP.md` has no checkboxes, so a status line was added under its Phase 3 heading, and `CLAUDE.md` got a Phase 3 line) and run `python -m pytest -q` (135 passed). No CSV of ours is in git.
- [ ] **Open the pull request `p3-predictor` into `main`** (Riddhi does this; a description is drafted in the chat). Not done yet.
- [x] Hand Parth/Mehak what the later phases (assistant, demo) need: where the predictions file is, and a per-series table. The table is given with the warning that it is not a reliable ranking.

**Result (2026-11-03):** `docs/results/phase3_forecast.md` (final write-up, with every limit above) and D-25 in `docs/decisions.md`. The write-up lists the predictions files and has a
per-series PR-AUC table (A+, both families) with the explicit warning not to present it as strongest/weakest: 25 to 29 test months and 5 to 9 positives per series, and the two
model families disagree (rank correlation 0.41).

---

## Timeline

| Day | Phase | Output |
|---|---|---|
| 1 | 0, start 1 | files in place, dataset skeleton |
| 2 | 1, start 2 | dataset + target tests |
| 3-4 | 2 | features + leakage test |
| 3-6 | 3 | A / A+ / A++ backtest |
| 7-9 | 4, 5 | B plugged in, tests, sensitivity |
| 10 | 6 | results doc, decision paragraph, PR |

Daily check-in message: what is done, what is blocked, what is needed from whom.

## Risks to watch

- **Leakage through shares:** a share for region-month t-7 must come from reports dated t-7 only. The lag applies to the share table, not just the counts.
- **Unfair B vs A++:** missing-share handling must be identical in both groups.
- **Rare positives:** metrics will have wide CIs. Do not read a 0.01 PR-AUC gap as a result.
- **Tuning on the test period:** pick settings on 2023 only; the test period (2024+) is looked at once per final configuration.
- **Missing region-months** (722 of 909): undefined, not zero. Do not fill with 0.

## Data notes (fill in during Phase 0)

- Files are in place (moved from the repo root on 2026-10-28), all gitignored:
  `data/interim/asrs_clean.csv`, `data/processed/{weather_region_month,bts_region_month,sparsity_series}.csv`,
  `data/processed/labels/{labels_long,region_month_shares}.csv`.
- Month format is `YYYY-MM` everywhere; region key is `region` (e.g. `Alaskan`, `New England`).
- `weather_region_month.csv` has exactly **one station per region** (8 regions), so no aggregation is needed.
  It has **no Alaskan and no Other** rows: those series have no weather. Decided in D-19 (see the last bullets): both are
  dropped from all four models, with Other run separately as a sensitivity check.
- `bts_region_month.csv`: `region, month, n_flights, pct_cancelled, pct_arr_del15, mean_*_delay_min`.
- `sparsity_series.csv` (50 rows = 10 regions x 5 categories) names the region column `airport` (it holds the
  region). There is **no "viable" column**: derive it with the thresholds in `configs/project.yaml` `sparsity:`
  (`mean_per_month >= 2.0` and `defined_months >= 24`) and check the count against `sparsity_report.md`
  (a quick check on the file gives 21 series with both tests, 33 with `defined_months >= 24`, 174 test positives in
  total; the report's pooled figure is 118 over viable series).
- `region_month_shares.csv` (9 regions, no `Other`, 2018-01 to 2026-05): `region, month, n_reports, cf_share_*, hf_share_*, gold_cf_share_*, gold_hf_share_*`.
- Phase 0 check (2026-10-28): all five files load (asrs 51,322 rows; weather 808; bts 1,030; sparsity 50; shares 722 x 61).
  Applying the two thresholds gives **21 viable series over 7 regions, 143 test positives**.
  I re-ran `scripts/sparsity_report.py` on the clean file: it reproduces `sparsity_series.csv` exactly and the
  verdict is GO. The "17 series / 118 positives" in D-2e is **stale**: the later taxonomy fix in D-7b
  (`atc issue` singular) raised it to 143, as D-7b states. Use 21 and 143 (109 after D-19). The stale 118 was
  also corrected in `PHASE0_CHECKLIST.md` and a comment in `configs/project.yaml`; `ROADMAP.md` and `PHASE2_3_PLAN.md` do not contain it.
- Only 8,864 of 45,725 reports in range (19.4%) have a resolved airport, so the series use that subset.
- **Decision (D-19, 2026-11-03): Alaskan and Other are dropped** from all four models, so every model is fitted on the
  same rows with real weather. Left: 6 regions, 16 series, 1,334 rows, **109 test positives** (not 140; `Other` carried
  34 of the 143). Apply the filter in Phase 2 identically to A, A+, A++ and B.
- Pooled base rate: 0.187 over all months, 0.238 in the test period (see Phase 1 result).
