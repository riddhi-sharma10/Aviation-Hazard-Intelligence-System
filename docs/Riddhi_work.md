# Riddhi's work plan (P3: Predictor, Phase 3)

Branch: `p3-predictor`. Source plan: `docs/PHASE2_3_PLAN.md` (section P3). Record every decision in `docs/decisions.md` (next free ID after D-17) with reason and date.

**Goal:** forecast whether an FAA-region x category month is *elevated*, and answer one question honestly: **does Model B (text-classifier shares) beat A+ (raw ASRS counts)?** B vs A alone proves nothing.

> **Phase 5 (Assistant) plan: see the last section of this file, "Phase 5 - Assistant: Riddhi's implementation plan (D-31)".** Everything above that section is the finished Phase 3 predictor work (merged into `main` on 2026-11-03). The Phase 5 section starts with a status table (A to D done, E in progress).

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
- [x] ~~Open the pull request `p3-predictor` into `main`~~ Not needed: the branch was merged into `main` directly on 2026-11-03 (merge commit `9e66bb5`) and deleted.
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

---

# Phase 5 - Assistant: Riddhi's implementation plan (D-31)

Source: `docs/phase5.md` (section "Riddhi"). Decision ID reserved for you: **D-31** (D-29 Manya, D-30 Mehak). Planned 2026-11-14; the team plan is about 7 working days and the code freeze is Dec 10.
Your part: **forecast evidence, the citation checker, the evaluation and the write-up.** You are the one who measures whether the assistant is any good, so you also own the dev/test question split.

**Rules that apply to every step** (from `CLAUDE.md`, D-15 and `phase5.md`): zero cost and no LLM calls; every claim carries a citation or the assistant refuses; a graph path is an association, never "causes";
a forecast is always shown next to its base rate and series are never ranked (`docs/results/phase3_forecast.md`); index narratives only, never the synopsis, and the ACN is metadata; never tune on
`configs/eval_sets/eval_acns.txt`; thresholds are tuned on **dev** questions only, frozen, and the **test** questions are scored once; no synthetic numbers in any result; no CSV or index goes into git;
a test with every new function in `src/`; `python -m pytest -q` passes before every push; work in small commits straight to `main` with `git pull --rebase` first, under your own name.

**Environment note:** in this shell plain `python` is 3.10 and has no pandas. Use `py` (3.13, has pandas and scikit-learn) or run `pip install -r requirements.txt` first. Baseline on 2026-11-14: `py -m pytest -q` = 146 passed.
The human ASRS codes in `asrs_clean.csv` are JSON lists stored as text, so read the file with `ahis.asrs.loader.read_clean` (it parses them) and not with plain `pd.read_csv`.

## Status of Phase 5 (2026-11-15)

| Phase | State |
|---|---|
| A setup, pinned predictions file, payload shapes | **Done**, pinned by `tests/test_assistant_contract.py`; Manya and Mehak both confirmed the file hash |
| B question set (20 dev, 30 test) | **Done**, committed, test file frozen by hash (`FROZEN.txt`), freeze checked after the teammates' code landed |
| C `forecast_evidence` | **Done**, 30 tests, confirmed on Mehak's machine (D09 to D12 answer) |
| D `verify.py` citation checker | **Done**, 26 tests, run on real dev answers; its agreement with a human reading is measured in Phase F |
| E `eval_assistant.py` | **Done** (2026-11-15): scoring, intervals, wording checks and the scored-once guard, 22 tests, reviewed for bugs; first dev run 19 of 20 |
| F hand-check of 30 citations | **Done (2026-11-15)**: reading and second look by Riddhi, scored; 28 of 40 agree, 12 disagreements, all 12 attributed to the analysts' codes. Reviewed and approved; D-31 hand-check conclusion written. |
| G final run on the test questions and write-up | **Done (2026-11-15)**: both teammates had frozen their rules (Manya D-34, Mehak D-30 `14c8f5f`); after Phase F the test questions were scored once, 27 of 30 correct; write-up `docs/results/phase5_assistant.md`. |

- All of A to D is committed and pushed to `main` (last commit `0bd598d`). Full suite 276 passed. First end-to-end dev run: 18 of 20 correct; after Manya's D-32 fix (`d2a15fa`, D04 was wrongly refused because the refusal threshold was tuned without the label filter): **19 of 20**, the one wrong is D13 (a satellite colliding with a spacecraft), the known limit of similarity-based refusal (D-29). No dev question was changed.
- **Teammates:** Manya built the index, the refusal rule (0.30 similarity, at least 3 hits, D-29) and the D04 fix (D-32). Mehak built `types.py`, the graph evidence, the router and the answer builder with `ask.py` and a dev runner (D-30); she confirmed my forecast module on her machine. Both said they have not opened or tuned on `test.yaml`.
- **Teammates' decisions (2026-11-15):** **Manya froze her side (D-34, `f78c6ea`):** min_hits 3, min_score 0.30, the label filter on human codes only (D-33, `cb4d9cf`; my 83% precision check on 430 label-filter citations was the reason, and her write-up will say so) and the D-32 logic in `compose.answer`; `compose.answer(question)` keeps its signature; D13 stays a reported failure, no keyword patch. Her dev run is 19 of 20 (only D13 wrong), and so is mine.
- **Mehak froze her router rules (D-30, commit `14c8f5f`, 2026-11-15) and confirmed D-33 (label filter on human codes only);** `compose.answer(question)` is unchanged; her dev run is 19 of 20 and her full suite 297 passed. The final run was done once after Phase F (so that any `verify.py` fix would have been in before the test questions were scored; none was needed): 27 of 30 decisions correct, lock `finished`, test questions spent.
- **What the label-filter decision does to my numbers:** with the filter on human codes only (D-33), report-citation precision is about 100% by construction (dev: 20 supported, 0 not supported, 5 cannot tell), so the write-up must say so and must not present it as an achievement; the informative measures are the Phase F hand-check, the refusal accuracy and the graph citations (dev: 8 of 12 supported, because the graph is built from classifier labels). The committed dev report `docs/results/phase5_assistant_dev.md` still shows the earlier numbers (before D-33) and is regenerated before Phase F.
- **Optional:** ask Parth to read the gold answers of the test questions for mistakes (he is not tuning anything).

## What you build and who depends on whom

| You deliver | File | Who needs it | When |
|---|---|---|---|
| The predictions file, shared | `data/processed/forecast/predictions.csv` (Drive zip) | Manya, Mehak (the same numbers everywhere) | Day 1 |
| The frozen question set | `configs/assistant_questions/dev.yaml`, `test.yaml` | Manya and Mehak **cannot start tuning until this is committed** | Day 2 |
| `forecast_evidence.lookup()` | `src/ahis/assistant/forecast_evidence.py` | Mehak's `compose.answer()` | Day 4 |
| `verify.check()` | `src/ahis/assistant/verify.py` | your evaluation | Day 4 |
| The evaluation | `scripts/eval_assistant.py` | the team, for tuning on dev | Day 5 |
| The write-up and decision | `docs/results/phase5_assistant.md`, D-31 | the final report | Day 7 |

You depend on: Mehak's `src/ahis/assistant/types.py` (`Evidence`, `Answer`, day 1), Manya's index and `search()` (real report citations, day 3 to 5) and Mehak's `compose.answer()` (day 5).
Until those exist, code against Mehak's hand-made fixtures and a stub answerer of your own (testing only).

---

## Phase A - Setup and the shared predictions file (Day 1)

- [x] `git pull --rebase origin main`: `origin/main` and local `main` are both at `2699cf8`, nothing new (2026-11-14). `py -m pytest -q` = 146 passed.
- [x] Read (2026-11-14): D-26, D-27, D-28, `docs/KNOWN_LIMITATIONS.md`, `docs/results/phase4_summary.md`, `src/ahis/graph/` (`build.py`, `search.py`). What matters for this part:
  - graph nodes are `axis:label` ids on the axes `anomaly`, `contributing_factor`, `human_factor`, plus `hazard` nodes (gold-derived, D-18). Label names repeat across axes, so a bare label is ambiguous;
  - `search.explain_path` returns `{path: [bare labels], steps: [{from, to, confidence, cond_prob, n_acns, acns}], note}` (bare label names, **no axis**) and `ASSOCIATION_NOTE`;
  - the graph has 765 edges after the lift filter (D-28), paths are about 2 hops, and its value is the supporting ACNs;
  - the assistant must carry the standing limits: hgb is machine-dependent (D-26), the audit is small (D-26), Alaskan and Other are out (D-19), classifier labels are noisy.
- [x] **Pinned the predictions file and checked it.** `data/processed/forecast/predictions.csv`: 270,376 bytes, 3,656 rows, 16 series, 457 test rows, 109 positives, months 2024-01 to 2026-05,
  sha256 `f61442897e760a3c77c3b55ec9e3281c8105cdeea6a436300dc390295f128d96`; hgb A+ PR-AUC 0.264 and logreg A+ 0.286, as in the Phase 3 tables.
  Zip with a README (hash, where to put it, do-not-regenerate note): `data/processed/forecast/predictions_phase3_pinned.zip` (41,714 bytes; round-trips to the same hash; gitignored).
- [x] **Uploaded to Drive by Riddhi (2026-11-14).** **Manya confirmed (2026-11-14): file received, hash matches, not regenerated. Mehak confirmed (2026-11-14): copied it to `data/processed/forecast/predictions.csv`, sha256 matches the README.** Original step: upload that zip and send the link to Manya and Mehak (neither has the file, checked 2026-11-13). Do not regenerate it for them (D-26).
- [x] Mehak's `types.py` landed (2026-11-14, commit fe9f846; `Evidence`, `Answer`, 12 refusal reasons). Original note: wait for Mehak's `types.py`. **Not on `main` yet** (`src/ahis/assistant/` does not exist, 2026-11-14). Until it lands, code against the shapes in `phase5.md`. Do not edit the `assistant:` section of `configs/project.yaml` yourself: Manya creates it (`retrieval`, `answers`, `evaluation`; yours is `evaluation`).
- [x] **Agree the payload keys with Manya and Mehak** (Agreed 2026-11-14: Manya's report payload has string ACNs and `acn, axis, label, snippet, human_codes, predicted_labels`, with `human_codes` as canonical labels by axis (read in `index.build_meta`); Mehak's graph payload has the node ids `source` and `target` next to `from` and `to` (D-30), and D-30 confirms her graph also isolates the same 4 labels, so the `no_path` questions stand) (message drafted in the chat; not sent). Your checker reads what they produce. Corrected after reading the real graph code:
  - report evidence: `payload = {"axis": "contributing_factor", "label": "Fatigue", "snippet": "...", "human_codes": {...}, "predicted_labels": {...}}`, `acns` as strings;
  - graph_path evidence: `payload = {"steps": [{"source": "axis:label", "target": "axis:label", "from": "Label", "to": "Label", "cond_prob": 0.4, "n_acns": 57, "acns": ["..."]}], "note": ASSOCIATION_NOTE}`.
    **Add the node ids (`source`, `target`) next to `explain_path`'s bare `from`/`to`**, otherwise the checker cannot tell which axis a label is on (the label names repeat across axes);
  - forecast evidence: mine (Phase C);
  - ACNs are **strings** everywhere: `read_clean` gives text ACNs, `labels_long.csv` gives integers, so coerce at the boundary. Axis names are the taxonomy ones (`anomaly`, `contributing_factor`, `human_factor`, `primary_problem`) plus `hazard`.
  - the human codes in the clean file are lists of raw ASRS strings (for example "ATC Issue All Types"), not canonical labels: the checker maps them with `taxonomy.canonicalize`.
- [x] **Manya's retrieval index received and placed (2026-11-14)** in `data/processed/assistant/` (`embeddings.npy` 79 MB, `meta.csv` 51 MB, `index_info.json`; gitignored): 51,319 reports, 384 dimensions, rows match, vectors normalised, ACNs unique strings, split counts train 32,308 / val 4,591 / test 14,420. `sentence-transformers` 5.6.0 is installed; the model weights downloaded once from Hugging Face. **First end-to-end dev run with the real index, graph and forecast module: 18 correct, 2 wrong, 0 blocked of 20** (`scripts/run_dev_questions.py`). The 2 wrong: D04 wrongly refused (the label filter plus the region filter lowers the similarity below the refusal threshold, which was tuned with the region filter only) and D13 wrongly answered (known, D-29).
- [x] D-31 stub opened in `docs/decisions.md` (the pinned file and its hash are recorded). It is not pushed yet.

Done when: both teammates have the predictions file, the payload keys are agreed in writing, and the stub D-31 is pushed. **CLOSED 2026-11-14:**
- Predictions file: both teammates have it and confirmed the hash by message (Manya and Mehak); locally the file, `configs/project.yaml` and the zip all give sha256 `f614...d128d96`.
- Payload keys: agreed in messages and now **pinned by a test** (`tests/test_assistant_contract.py`, 6 tests): report evidence (string ACN, axis, label, snippet, human codes and predicted labels as canonical labels by axis), graph evidence (steps with node ids `source`/`target` next to `from`/`to`, `cond_prob`, `n_acns`, string ACNs, association note) and forecast evidence. The test runs on hand-made data everywhere and on the real index, graph and predictions file here; it was checked to fail on 5 deliberately broken payloads.
- D-31 stub: pushed (commit `7e52a3e`, on `origin/main`).
- Also done: Mehak's `types.py` is on `main`, Manya's index is placed at `data/processed/assistant/`, Mehak's graph isolates the same 4 labels (762 edges), and the first end-to-end dev run is 18 correct, 2 wrong, 0 blocked.
- Full suite 239 passed. The Phase C files and this test are written but not yet committed.

## Phase B - The question set, written first (Day 1-2) **(blocks Manya and Mehak)**

Files: `configs/assistant_questions/dev.yaml`, `configs/assistant_questions/test.yaml`, `tests/test_assistant_questions.py`.

- [x] About **50 questions**, each with `id`, `question`, `type` (`report` / `link` / `forecast` / `other`), `expected` (`answer` / `refuse`), `must_reframe` (true for a causal question that must be answered as an association), `reason` (why a refusal is the right behaviour), and the gold hints needed to score it
  (labels, region, category, month). The plan tags questions answerable or unanswerable; `must_reframe` is a flag on top of that. Record the choice in D-31.
- [x] Suggested mix (adjust, but keep every type in both splits): about 30 answerable (about 10 report lookups, 10 label links, 10 forecasts) and about 20 unanswerable: a label that is not in the taxonomy, a link with no path in the graph,
  a region or topic with no reports, the Alaskan or Other region, a month before 2024-01 or after 2026-05, a future month, a request to rank series as strongest or weakest, a causal question ("what causes X?") marked `must_reframe`,
  and out-of-scope questions (weather today, advice). Also include a few edge cases: a valid label with a very rare partner, a label spelled differently from the taxonomy.
- [x] **Split into dev and test**, stratified by type and by `expected`: about 20 dev and about 30 test. Dev is for Manya and Mehak to tune thresholds and router rules on; test is frozen and scored once.
- [x] **Write the questions without looking at the assistant's outputs**, and never copy ACNs from `eval_acns.txt` into them. Use only the taxonomy (`configs/taxonomy_v1.yaml`), the 16 series in `data/processed/forecast/dataset.csv` and the graph's node list for valid names.
- [x] Tests: every id is unique; every `expected` and `type` value is valid; every named label exists in the taxonomy (except those deliberately invalid, flagged `invalid_label: true`); forecast questions that should be answerable name one of the 16 series and a month in 2024-01..2026-05;
  the dev and test files share no question; each split has every type.
- [x] Commit and push, then message the team: "questions are frozen, you can start tuning on dev only". Freeze the **test** file: after this commit it changes only with a written reason in D-31.

Done when: the question set is committed with its test, and Manya and Mehak have been told.

**Result (2026-11-14), committed and pushed (commits `034d608`, `cfec210`, `8175963`, `ca95730`):** `configs/assistant_questions/dev.yaml` (20 questions), `configs/assistant_questions/test.yaml` (30), `configs/assistant_questions/FROZEN.txt` (parsed-content hash of the test file),
`tests/test_assistant_questions.py` (10 tests). Full suite: 156 passed.
- Mix: dev 12 answer + 8 refuse; test 18 answer + 12 refuse. Each type (report, link, forecast, other) and both expectations appear in both splits. 3 `must_reframe` causal link questions (1 dev, 2 test).
  All 11 refusal reasons are used: no_evidence, not_in_data, unknown_label, no_path, dropped_region, month_out_of_range, future_month, series_not_viable, series_month_not_covered, ranking_request, out_of_scope.
- Written from the taxonomy, the 16 series and the graph's node list only, before any assistant output existed. No ACN appears in any question (a test enforces it, and also checks the locked eval ACN list).
- Gold checked against the real data: every answerable forecast question has a row in `predictions.csv`, and every forecast refusal has none (0 problems). Every answerable report question names a label (or region and label) with at least 53 human-coded reports (smallest: Southern airspace violations 53, Northwest Mountain weather 93). Link questions use direct graph edges (support 70 to 8,205 reports).
- `no_path` questions use the 4 labels that are isolated after the lift filter (D-28): Deviation / Discrepancy - Procedural, No Specific Anomaly Occurred, Other, Logbook Entry. Checked on a graph I rebuilt on 2026-11-14 (762 edges; D-28 says 765, a 3-edge difference in a local rebuild).
  **Confirmed by Mehak (2026-11-14): her graph has the same 4 isolated labels and 762 edges, and D05 to D08 are direct single edges, so no question needed changing.**
- The tests were checked to fail on four deliberately broken questions (a month out of range, an uncovered month marked covered, an unknown label, an ACN-like number).
- **Two suggested edge cases were not included, on purpose:** a valid label with a very rare partner (whether it should be answered depends on the edge threshold, so the gold would be arguable) and a label spelled differently from the taxonomy as a separate case (many questions already use a paraphrase or lower case, for example "training or qualification problems", "track and heading deviations", "fatigue").
- **Gold re-checked against the data after the first end-to-end dev run (2026-11-14), because the run got two dev questions wrong:**
  - **D04** (ground incursions in the Eastern region, answer expected) is wrongly refused by the pipeline, but the gold is right: there are 134 human-coded Ground Incursion reports in the Eastern region. The fault is the refusal threshold being used with a label filter it was not tuned with (D-29 vs `compose.py`), not the question.
  - **D13** (a satellite colliding with a spacecraft, refusal expected) is wrongly answered, and the gold is right: of 51,322 reports, 339 mention a satellite (GPS and communication context), 21 mention a spacecraft, rocket or launch, none mentions both, and none describes such a collision. So D13 is a fair, hard question, as Manya found.
  - Neither question was changed. Changing a dev question to make the assistant pass would defeat its purpose.
- **Test file freeze:** `test.yaml` is pinned by hash in `FROZEN.txt`; a test fails if it changes. To change it, write the reason in D-31 and update the hash.
- **Verification that the freeze held (2026-11-14, after the teammates' code landed):**
  - The question files were committed at 15:02:09 to 15:02:10, before any assistant code existed (Manya's first commit 16:04, Mehak's 16:07), so the questions predate every assistant output.
  - Only `dev.yaml` is read by any teammate script or test (`scripts/refusal_dev.py`, `scripts/run_dev_questions.py`, `tests/test_assistant.py`); `test.yaml` appears only in comments saying it is not read.
  - None of the distinctive test-only wording (submarine, salary, profits, poem, "pilot who", turbulence severity, staffing shortage, January 2027, equipment problems in) appears in the assistant code, scripts or config, so nothing was tuned to a test question.
  - `test.yaml` is byte-for-byte what was pushed, and its parsed-content hash matches `FROZEN.txt` (the freeze test passes).
  - Both teammates stated they have not opened or tuned on the test questions (Manya's message and D-29: "`test.yaml` was never opened"; Mehak's message and D-30: "the test questions have not been used for any rule").
  - Not verifiable and so not claimed: that nobody read the test file out of curiosity. The guard in Phase E (score once, record the commit hash) is the remaining protection.

## Phase C - `forecast_evidence.lookup()` (Day 3-4)

Files: `src/ahis/assistant/forecast_evidence.py`, `tests/test_forecast_evidence.py`.

- [x] Load the pinned predictions file once (path from the `assistant:` config section, not hardcoded) and index it by `(region, category, month)`. Accept loose input (case, spaces, underscores) for region and category and normalise it.
- [x] `lookup(region, category, month) -> Evidence | None` returns `Evidence(kind="forecast")` with `acns = []`, `score = 1.0` and a payload holding: the probability from **both A+ models (logreg and hgb)**, the **actual outcome** (elevated or not), the **base rate** and the **standing caveat** text.
  **Which model to show is decided here and recorded in D-31:** the A+ control, both families, because showing B alone would favour the text signal (`phase5.md`).
- [x] **Which base rate:** show the series' base rate known at forecast time (its elevated share before the test period, computed from `dataset.csv`) **and** the pooled test base rate 0.239. Do not show a base rate that uses the test outcomes without saying so. Record the choice.
- [x] Caveat text (fixed, in one place): forecasts here are weak (every model is only slightly above the 0.239 base rate, PR-AUC 0.25 to 0.29), an elevated month means a count above the 12-month mean plus one standard deviation, hgb numbers vary by machine (D-26), and the latest months may be incomplete (filing lag).
- [x] Return `None` outside the 16 series and the 29 test months. Add `explain_none(region, category, month) -> str` that gives the **reason**, so the assistant says why instead of inventing a number: unknown series; Alaskan or Other (dropped, D-19); a month before 2024-01 (training and tuning period, no out-of-sample forecast);
  a month after 2026-05 (no data yet); a series that is not viable. The contract in `phase5.md` returns only `None`; this companion function is the agreed way to get the reason, so tell Mehak.
- [x] Do **not** add any function that ranks or sorts series by score (the write-up forbids it). A test checks that the module exposes none.
- [x] Tests (hand-made predictions file, synthetic, for testing only): a known row is found with the right probability, outcome and base rate; out-of-range inputs return `None` and a matching reason; input is normalised; the caveat is always present; the base rate is always present.

Done when: Mehak can call `lookup()` and `explain_none()`, the model and base-rate choice is written in D-31, and tests pass.

**Result (2026-11-14), written and tested, not yet committed:** `src/ahis/assistant/forecast_evidence.py`, `scripts/make_forecast_base_rates.py`, `configs/forecast_base_rates.yaml` (16 numbers), the `assistant.evaluation:` keys in `configs/project.yaml`,
`tests/test_forecast_evidence.py` (now 30 tests). Full suite: 247 passed (it includes Manya's and Mehak's tests).
- **Contract with Mehak's `compose.py`** (she coded it before I wrote the module; I matched it): `lookup(region, category, month)` returns an `Evidence(kind="forecast")` whose payload has `probabilities`, `actual`, `base_rate_series`, `base_rate_pooled` and `caveat`;
  `explain_none(region, category, month)` returns a sentence. Extras for my checker: `probabilities_raw` (keys `logreg`, `hgb`), `group`, `source` (file name and sha256), `region`, `category`, `month`. `why_none()` also returns the refusal reason code.
- **Which model:** the A+ control, both families, shown as "logistic regression" and "gradient boosting" (compose prints the keys, so they are readable names). Never Model B.
- **Which base rate:** the series' share of elevated months before 2024-01, known at forecast time (0.05 to 0.23 over the 16 series, from `dataset.csv`, stored in `configs/forecast_base_rates.yaml` so teammates do not need `dataset.csv`), and the pooled test rate 0.239. No test outcome is used for the series rate.
  The shown "actual" outcome is historical and labelled as such in the answer text.
- **Why a forecast is missing** (`why_none`): dropped region (Alaskan, Other, New England, Central, or an unknown region), month before 2024-01, month after 2026-05, a series outside the 16 (or a category not forecast), a month inside the range with no row, or a malformed month.
- **Checked on the real files:** all 457 backtest rows are reachable (16 series), the pinned hash matches, and for **all 16 forecast questions that name a series, in both dev and test, `lookup` returns a row for every answerable one and `None` with exactly the tagged refusal reason for every refusal** (no mismatch).
  Mehak's `scripts/run_dev_questions.py` now gives 15 correct, 0 wrong, 5 blocked (the 5 blocked ones need the retrieval index, which is not on this machine); D09 to D12 now answer with a forecast row.
- **Completed and verified further (2026-11-15):**
  - Input edge cases: a missing or blank region, category or month gives `unclear_forecast` (not a wrong-region message); months like `2024-5` or a pandas Period are accepted; `2024-13`, `May 2024`, `05/2024` are not guessed.
  - File guard: a missing predictions file raises a clear message that says not to regenerate it; a file whose sha256 differs from the pinned one raises a warning and sets `matches_pinned` to false (both tested).
  - **Every one of the 914 A+ rows (457 x 2 models) is returned exactly** (probability to 1e-12, outcome, group), and Model B's probabilities are never the ones shown (checked on every row where A+ and B differ).
  - **Every number quoted in the caveat is re-derived from the pinned file:** A+ PR-AUC 0.26 and 0.29, base rate 0.24.
  - The series base rate is not computed from test outcomes (it differs from the series' test rate) and all 16 lie strictly between 0 and 1.
  - **Through Mehak's answer builder, all 7 dev forecast questions behave as tagged** (D09 to D12 answered with the base rate and caveat; D16, D17, D18 refused with the tagged reason). Only dev questions were run through the assistant; the test questions were checked at the table level only (gold against the file), never through the assistant.
  - **Fresh-clone check:** a new clone of the repo with only `predictions.csv` added (what Manya and Mehak have: no `dataset.csv`, no index, no graph) gives 32 passed and 4 skipped (the four tests that need those files), the lookup works and the hash matches.
- **Confirmed by Mehak on her machine (2026-11-15, after pulling 3a4beb7):** 245 tests passed, 2 skipped; `lookup()` gives forecast evidence for D09 to D12 and `explain_none()` gives sensible reasons (Alaskan has no viable series; 2020-01 is before the forecast period); her dev runner gives 15 correct, 0 wrong, 5 blocked, and D09 to D12 each answer with one citation. The 5 blocked are D01 to D04 and D13, which need Manya's retrieval index (`data/processed/assistant/`: `embeddings.npy`, `meta.csv`, `index_info.json`); she does not have it yet, so the cause is a missing gitignored file, not a code fault. This closes Phase C's "done when" (Mehak can call `lookup()` and `explain_none()`).
- A forecast answer reads: the two probabilities, whether the month was elevated, the series and pooled base rates, then the caveat (weak models, what "elevated" means, hgb varies by machine, recent months may be incomplete).
- Nothing in the module ranks or sorts series (a test checks the public names). It does not rank, by design.

## Phase D - `verify.check()`, the citation checker (Day 3-4)

Files: `src/ahis/assistant/verify.py`, `tests/test_verify.py`.

- [x] Types: a `Verdict` (ACN or evidence unit, claimed label, status `supported` / `not_supported` / `cannot_tell`, the signals used). `check(evidence) -> list[Verdict]` (one per citation).
- [x] **Signal 1, the one that decides: the human ASRS codes.** A report cited for label X is `supported` if X is in that report's human codes on the right axis (use `taxonomy.canonicalize`, so a raw value like "ATC Issue All Types" maps to its label; hazard categories via `map_hazard_categories`).
  `not_supported` if the codes exist and X is absent. `cannot_tell` if the report has no codes on that axis or the ACN is not in the corpus. Never use the classifier's predicted labels for this verdict: they are what the graph was built from, so that would be circular.
- [x] **Signal 2, informational only: narrative similarity.** Compare the cited narrative with the other reports that carry the label in their human codes (TF-IDF cosine to the label's centroid, centroid built from the **train** split only, never `eval_acns`). Store the score and its percentile in the verdict; it does not change the status.
  It exists so the write-up can say how often the two signals agree.
- [x] **Graph paths:** check the supporting ACNs of every edge against **both** end labels with the same rule, and report the result per edge. A low score here partly measures **classifier noise** (the graph came from predicted labels, micro F1 about 0.69 on contributing factors and 0.50 on human factors),
  so keep the two readings separate in the write-up: "assistant error" cannot be told apart from "noisy label" without the hand-check.
- [x] **Forecast evidence:** `supported` if the probabilities, outcome and base rate in the payload match the predictions file; `not_supported` on any mismatch; `cannot_tell` if the row is missing.
- [x] Load the codes once through `loader.read_clean` into a dict keyed by string ACN (the clean file has ACNs as text, the labels file as numbers, so coerce). Do not keep the whole 112 MB table inside the verdicts.
- [x] Tests (tiny hand-made corpus): label present gives supported; label absent gives not_supported; missing codes or unknown ACN gives cannot_tell; canonicalisation works; a graph path with one unsupported edge is reported per edge; a mismatched forecast row is not_supported; signal 2 never changes the status;
  an ACN type mismatch (int vs str) is handled.

Done when: `check()` works on report, graph_path and forecast evidence with tests passing, and the circularity note is written down for the write-up.

**Result (2026-11-15), written and tested, not yet committed:** `src/ahis/assistant/verify.py`, `tests/test_verify.py` (26 tests, about one minute because two of them read the real 112 MB clean table once). Full suite: 273 passed.
- **API:** `Corpus.from_clean()` (human codes, hazard categories, months and narratives for 51,319 reports, ACNs as strings), `check(evidence, ...)` -> list of `Verdict`, `check_all`, **`check_answer(answer, ...)`** (scores what the user is shown: the reports listed in the text, the first 3 supporting ACNs of each graph step named in the text, every forecast row; a refused answer has no verdicts), `shown_acns(text)`, `summarize`, `precision`. Scopes: `shown` (default for answers), `cited` (`Evidence.acns`), `all` (every ACN stored on an edge).
  A `Verdict` has the unit (ACN or forecast row), the claim, the status (`supported` / `not_supported` / `cannot_tell`), the reason, the edge number for graph citations, `in_human`, `in_predicted` and a `signals` dict.
- **Signal 1 decides (human ASRS codes):** supported if the label is in the report's human codes on the cited axis (raw strings are mapped with `taxonomy.canonicalize`); not supported if codes exist and the label is absent; cannot tell if the ACN is unknown, the report has no codes on that axis, or the citation has no label claim (a free-text match).
  `in_predicted` is recorded from the evidence but never decides. A `payload_codes_agree` flag checks that the human codes the evidence states equal the corpus's. The corpus reads `asrs_clean.csv`, not the retrieval index; on the real data the two paths give identical codes for a random 2,000 reports.
- **Signal 2 (informational only):** TF-IDF cosine and percentile against the centroid of the train reports carrying the label, the cited report left out of its own centroid; tested to never change a status.
- **Signal 2 checked on the real corpus (2026-11-15):** corpus load 39 s, TF-IDF fit on the 32,308 train narratives 11 s (25,093 terms), scoring is instant. Sanity: the mean cosine to the Fatigue centroid is 0.242 for fatigue-coded train reports and 0.169 for others, so it carries signal. It also shows why it must not decide: two of the ten fatigue-filter citations that the human codes do **not** support score 0.28 and 0.30 (percentiles 0.69 and 0.77), because they read like fatigue reports; similarity cannot tell "mentions tiredness" from "analysts coded it", and cannot read negation (D-29).
- **Graph paths:** each cited supporting ACN of each edge is checked against both end labels (a hazard end from the human anomaly codes); an unsupported end beats an undecidable one. `scope="cited"` (default) checks the ACNs in `Evidence.acns`; `scope="all"` checks every ACN stored on the edge (up to 20) to measure the edge itself.
- **Forecast rows:** supported if the raw probabilities, outcome and both base rates equal the pinned predictions file; not supported with the list of differing fields; cannot tell if the row does not exist.
- **Run on the real answers to the DEV questions (sanity check only; dev, rules not frozen, so these are not results):** every evidence kind works end to end. Report citations: 9 supported, 5 not supported, 1 cannot tell (15). Graph-edge citations: 13 / 6 / 1 (20); checking every stored ACN of the four dev edges: 53 / 26 / 1 (80). Forecast rows: 4 of 4 supported.
- **Caveats from the first Phase D report, and where each stands (2026-11-15):**
  1. **ACN lists in the graph answer (3 shown, 5 cited, up to 20 stored): resolved on my side.** `check_answer` scores what the text shows, and a test guards `SHOWN_PER_STEP` against drifting from `compose.py` (it fails if the text lists a different number of ACNs per step). Re-run on the real dev answers with this scope the graph citations are 8 supported, 4 not supported (12), reports 9 / 5 / 1 (15), forecast 4 of 4. These are dev numbers with the rules not frozen, so they are not results.
  2. **The retrieval label filter admits classifier-only reports: quantified, the decision is Manya's and Mehak's.** Query-independent check (no questions used): for each of the 43 taxonomy labels with at least 50 human-coded reports, search the label name with the label filter (k = 10) and check every citation against the human codes. 430 citations: **346 supported, 73 not supported, 11 cannot tell, precision 0.83**; only 10 of the 43 labels return 10 of 10 supported. The worst: Time Pressure 3 of 10, Troubleshooting 4 of 10, Confusion 5, ATC Issue 6, Company Policy 6, Environment - Non Weather Related 6, Procedure 6. Restricting the filter to human codes would make these 100% supported by construction, at the cost of retrieving only analyst-coded reports; keeping it means the write-up reports the lower precision with `in_predicted` showing classifier-only citations. The answer text already discloses the rule.
  3. **Verifier trust unmeasured: stays open by design.** It can only be measured by reading citations blind and comparing, which is the Phase F hand-check on the frozen dev run. Until then the checker is verified as code (tests, the two-path codes check, real answers), not as a measure of citation quality.
  4. **The dev-run numbers are preliminary.** They are recomputed in Phase E on the frozen rules; the test questions are scored once.
- **Circularity note for the write-up (required):** the graph's edge ACNs are reports where the classifier predicted both labels, and the retrieval filter also uses predicted labels. A citation that fails the human-code check therefore measures classifier noise (micro F1 about 0.69 on contributing factors and 0.50 on human factors) as much as assistant error. Only the Phase F hand-check can tell the two apart. The checker uses the human codes for the verdict precisely so it does not check the classifier against itself. Human codes are themselves noisy, so a "not supported" means "not in the analysts' codes", not "the report does not mention it" (similarity search also cannot read negation, D-29).

## Phase E - `scripts/eval_assistant.py` (Day 5)

Files: `scripts/eval_assistant.py`, `src/ahis/assistant/evaluation.py` (the logic, so it is testable), `tests/test_evaluation.py`.

- [x] Run a question set through Mehak's `answer(question) -> Answer` and score it. Until `compose.answer()` exists, run a stub answerer (testing only).
- [x] Metrics, each with a **bootstrap interval that resamples questions** (citations are nested inside questions, so do not resample citations alone; reuse `ahis.eval.metrics.bootstrap_ci` and write a small cluster version):
  - **citation precision:** supported / (supported + not_supported); `cannot_tell` is reported separately, and the table also gives a lower bound (cannot_tell counted as wrong) and an upper bound (cannot_tell dropped);
  - **refusal accuracy** on unanswerable questions (did it refuse?) and on answerable ones (did it answer?), with the confusion matrix;
  - **wrongly refused** (answerable but refused) and **wrongly answered** (unanswerable but answered), as counts and shares;
  - the same by question type (report / link / forecast / other).
- [x] **Automatic wording checks** over every answer, reported as pass/fail counts: no "cause", "causes" or "caused" for a graph path; every forecast answer shows the base rate; no series-ranking words ("strongest", "weakest", "best series"); every non-refused answer has at least one citation;
  a `must_reframe` question's answer uses "associated with" wording.
- [x] **Guard for the test set:** `--split dev` is free to run any time. `--split test` requires `--final`, records the git commit hash, the date and the frozen thresholds in `data/processed/assistant/test_run.json`, and refuses to run again while that file exists (delete it only with a written reason in D-31). This enforces "scored once".
- [x] Save per-question results (question id, answer text, citations, verdicts, flags) to `data/processed/assistant/eval_<split>.jsonl` (gitignored) and the summary table to `docs/results/phase5_assistant_<split>.md`.
- [x] Tests (synthetic, for testing only): a hand-made all-correct set scores 1.0 with zero wrong refusals; a deliberately wrong set (cites unrelated reports, refuses everything, answers everything) scores poorly and the bad cases are counted; the interval contains the point estimate;
  the test-set guard blocks a second run; the wording checks fire on a planted "causes".
- [x] Run on the **dev** questions as soon as Mehak's `answer()` exists and send Manya and Mehak the failure list so they can tune thresholds and rules.

Done when: the harness runs end to end on dev questions with the real components, the test guard works, and tests pass.

**Result (2026-11-15), written and tested, not yet committed:** `src/ahis/assistant/evaluation.py`, `scripts/eval_assistant.py`, `tests/test_evaluation.py` (22 tests), `assistant.evaluation:` settings in `configs/project.yaml` (questions folder, `n_boot` 1000, seed 42, output folders). Full suite 298 passed.
- **What it does:** calls `compose.answer` on each question; classifies the outcome (correct answer, correct refusal, wrongly refused, wrongly answered, error); checks every citation the user is shown with `verify.check_answer`; tests 7 wording rules; writes per-question results to `data/processed/assistant/eval_<split>.jsonl` (gitignored) and a summary to `docs/results/phase5_assistant_<split>.md`.
- **Metrics, all with 95% bootstrap intervals that resample questions (never citations alone):** decision accuracy, answerable questions answered, unanswerable questions refused, wrongly refused and wrongly answered (counts and question ids), refusals with the tagged reason, citation precision (all, reports, graph edges, forecast rows) with a lower bound that counts "cannot tell" as wrong, the classifier-versus-human cross-tab, and per-type counts. An answerer that raises is an `error` outcome, not a crash.
- **Wording rules (automatic):** no "cause/causes/caused" in the assistant's own sentences (quoted report snippets are excluded: a pilot's narrative may say "caused"; the first run flagged D01 for exactly that, a false positive I fixed); a forecast answer shows its base rate and the weak-forecast caveat; no series ranking in a forecast answer (the word "rank" inside a refusal is fine); every answer has a citation; no ACN in the text that is absent from the evidence; a "does X cause Y" question is answered as an association; every refusal carries a valid reason code.
- **The test questions are scored once:** `--split test` needs `--final`, which refuses to run if `data/processed/assistant/test_run.json` already exists, if `test.yaml` no longer matches `FROZEN.txt`, or if the working tree has uncommitted changes, and writes the lock (commit hash, date, assistant settings) before the assistant sees a question. `--final` on dev and the test split without `--final` are rejected. **I have not run the test split; no lock file exists.** Tests: the lock blocks a second run, a changed test file or a dirty tree blocks and writes no lock, and the real `FROZEN.txt` matches the committed file.
- **Tests with scripted answerers (synthetic, for testing only):** a perfect answerer scores 7 of 7 with citation precision 1.0 and every wording check passing; one that refuses everything has 4 wrong refusals and its refusals mostly carry the wrong tag; one that answers everything with unrelated reports has 3 wrong answers and citation precision 0; a crashing answerer gives errors; intervals contain the point estimate and are reproducible; each planted wording problem is caught. Three deliberate breaks of the scorer (wording check off, wrong answers counted correct, lock ignored) were each caught by a test.
- **Bugs found in a review of Phase E and fixed (2026-11-15), because the test run cannot be repeated:**
  1. **The lock was written before anything was loaded.** A missing index, graph or predictions file would have consumed the one test run with every question an error. The final run now loads everything, runs one answerable DEV question of each type as a **preflight**, and only then writes the lock (a failed preflight writes no lock).
  2. **A bug in the citation checker would have aborted the run half way.** It is now caught per question, recorded as `check_error`, shown in the report as "citation-checker errors (those citations are unscored)", and the decision is still scored.
  3. **A crash after the lock left it as "started".** Any failure after the lock (including Ctrl-C) now marks it `failed` with the error and keeps it, so nobody can peek at a partial result and run again; only a written reason in D-31 lets it be deleted. The raw results are written before the report so a report-writing failure cannot lose them.
  4. **A missing or hash-less `FROZEN.txt` raised a KeyError or an OSError** instead of a clear block; both are now `FinalRunBlocked`.
  5. **The causal-word rule flagged a quoted pilot narrative** (D01 on the first run); quoted report lines are now excluded (fixed earlier the same day).
  New tests: checker error recorded without aborting, preflight order, no lock on a failed preflight or a dirty tree, a crash and a Ctrl-C both mark the lock failed and keep it, missing or empty `FROZEN.txt`. **Rehearsal of the whole final flow on the real assistant** (preflight, lock, 20 questions, second run blocked) using a throw-away copy of the DEV questions as the "test" file: 19 of 20 decisions, 0 checker errors, lock `started`, second run blocked; the real test questions and the real lock were not touched.
- **First run on the real DEV questions (19 of 20 decisions correct; dev numbers, rules not frozen, so not results):** answerable questions answered 12 of 12; unanswerable refused 7 of 8; the one wrong is D13; all 7 refusals carry the tagged reason; 0 errors. Citation precision 74% [51%, 96%] (26 supported of 35 decided, 6 cannot tell, 13 questions): reports 14 of 19, graph edges 8 of 12, forecast rows 4 of 4. Report citations: 8 carried by both the human codes and the classifier, 6 by the human codes only, 5 by the classifier only. All wording checks pass. The intervals are wide because there are only 5 report and 4 graph questions.

## Phase F - Hand-check of 30 citations (Day 6)

- [x] Draw about 30 citations from the **dev** run (never from the test run), stratified: report, graph-edge and forecast citations, and each automatic verdict (supported, not supported, cannot tell), with a fixed random seed recorded in D-31.
- [x] **Judge them blind:** read the narrative (or check the forecast row) and write your own verdict for each **before** looking at the automatic one. Keep the sheet in `docs/results/phase5_handcheck.md` (acn, claim, your verdict, the automatic verdict, a one-line reason).
- [x] Report agreement with an interval (n is small, so say it is wide), the confusion between your verdicts and `verify.py`'s, and Cohen's kappa. List every disagreement and say which side was wrong.
  This tells the reader how far `verify.py` can be trusted and how much of a low graph-citation score is classifier noise.
- [x] Fix `verify.py` only for real bugs found here (then re-run dev), not to raise the score.
- [x] Finish **D-31**: the model and base-rate choice for forecasts, the question-set design and split, the verification rule, the scoring metrics, the test-once guard, and the hash of the predictions file.

Done when: the hand-check table and D-31 are pushed, and Manya and Mehak have frozen their thresholds and rules (their day 6).

**Status (2026-11-15): the sample is drawn and the tooling is written and tested; the blind reading is yours and is not done.** `src/ahis/assistant/handcheck.py`, `scripts/handcheck.py`, `tests/test_handcheck.py` (19 tests), and a one-line addition in `verify.py` (a report verdict now records its axis and label). Full suite 321 passed. Not yet committed.
- **What you do (3 commands, about 40 to 50 minutes of reading):** either read `data/processed/assistant/handcheck/blind.md` in an editor and fill in `verdicts.csv`, or run **`py scripts/handcheck.py fill`**, which shows each narrative in the terminal, asks one question per claim, saves after every answer, and lets you stop with `q` and resume. The file holds 30 items, 40 claims, about 10,500 words (gitignored because it holds narratives). One letter per claim: **y** the narrative shows the label, **n** it does not, **u** cannot tell. Judge from the narrative alone. A report that says "this was not a fatigue issue" does not show fatigue. Do not open `key.json` (the checker's verdicts) until you have finished. After scoring, fill `side_wrong` (`checker`, `codes` or `unclear`) for each disagreement.
- **Then:** `py scripts/handcheck.py score` writes `docs/results/phase5_handcheck.md` (agreement with an interval, Cohen's kappa, the 3x3 confusion, per-kind counts, every disagreement listed); `py scripts/handcheck.py annotate` asks, for each disagreement, which side was wrong (checker, the analysts' codes, unclear); run `score` again to put that into the result.
- **The sample (seed 42, from the frozen dev run):** 14 report citations spread over the dev report questions (D13's five free-text citations carry no label claim, so they are left out), 10 graph-edge citations (the edges with an end the checker rejected come first, then others at random; 2 claims each), and **6 control citations**. Items are shuffled and numbered H01 to H30 so the id does not reveal the kind. The sheet shows no ACN, no codes, no classifier labels and no verdicts (checked on the real file).
- **Why controls (a deviation from the plan, on purpose):** with the label filter on human codes only (D-33) every real report citation is supported by the codes, so a sample of real report citations has no automatic "not supported" and could not show whether the checker finds a real miss. A control is a report the old "either" filter would have returned whose human codes lack the label (the classifier vouched for it). Controls are marked in the key and never enter any citation precision.
- **Forecast rows are checked by a machine, not read:** the percentages and the outcome in the answer text are compared with the pinned predictions file, independently of the payload check. **All 4 dev forecast answers match the file** (D09 to D12).
- **Limits to state in the write-up:** about 40 claims, so every interval is wide; one reader; the reader knows the project, which is a possible bias; the narrative is read in full while the assistant shows 400 characters.
- **Why I did not do the reading:** it has to be your own judgement (the plan says so, and the point is to calibrate the checker against a person), and D-15 rules out using an LLM for evaluation work, so a reading by me would not be a valid result.  I checked everything that does not need a reader instead:
  - **Rehearsal of the whole command line on a throw-away copy of the real sample with a simulated reader** (clearly not a result; the real files were not touched): `score` on a reader who disagrees on 5 of 40 claims gives agreement 35 of 40 and kappa 0.70, lists the 5 disagreements, the confusion table and the 4 forecast checks; `sample` refuses to overwrite a filled `verdicts.csv`; `fill` with `q` saves the first answers and the next run resumes without asking again; `score` on an incomplete sheet names the missing claim.
  - 19 unit tests: counts, no duplicates, no free-text citations, spread over questions, reproducible sample, ids that do not reveal the kind, a sheet with no verdict, code, kind or ACN, validation of the verdicts, kappa on a known example, perfect and opposite readers, the written report, the mechanical forecast check, control selection, and the terminal reading and annotation (resume, quit, notes, rejected answers).
  - A reader who knows that 6 of the 30 items are controls can guess that about one in five is a miss; this is a small bias and is stated in the write-up.
- **The reading was done by Riddhi (2026-11-15)** and saved as `completed_verdicts.csv` (40 claims: 38 y, 2 n, 0 u); it was copied over `verdicts.csv` (the empty template is kept as `verdicts_template_empty.csv`) and scored with `py scripts/handcheck.py score` -> `docs/results/phase5_handcheck.md`.
- **First scoring (before the `annotate` pass, so no "which side was wrong" yet):** the checker and the reader agree on **28 of 40 claims = 0.70 [0.54, 0.83]**; Cohen's kappa -0.09 [-0.19, 0.00]. Where the checker said supported (30 claims) the reader agreed on 28 (0.93 [0.83, 1.00]); where the checker said not supported (10 claims) the reader agreed on **0 of 10** (the reader said the narrative shows the label every time). By kind: reports 12 of 14 agree, graph edges 16 of 20, controls 0 of 6. The 12 disagreements: 10 are "checker not supported, reader supported" (all 6 controls and the 4 rejected graph ends: Workload, Fatigue, Staffing, Workload), 2 are "checker supported, reader not supported" (H12, a D04 Ground Incursion report, and H27, ACN 1972632 cited for Fatigue). All 4 forecast answers match the pinned file.
- **How to read this honestly (not yet a conclusion):** (a) with a reader who says y to 38 of 40, kappa is near 0 almost by construction (one rater almost constant), so the agreement rate and the two confirmation rates are the useful numbers; (b) the 10 checker rejections that the reader did not confirm are either **code noise** (the analysts' codes miss a label the narrative shows, which would mean "not supported" overstates the assistant's errors) or **a lenient reading**; the 2 reader rejections of supported reports are the known negation and code-noise cases (D-29). The `annotate` pass, where each of the 12 disagreements is looked at again and the side that was wrong is recorded, is what separates these, and it is not done yet. No D-31 conclusion until it is.
- **The second look (annotation pass) is done (2026-11-15).** The 12 decisions were made by Riddhi after re-reading each narrative with the analysts' codes and the checker's verdict (`py scripts/handcheck.py annotate`, answers `o` x 12; I only entered them and made no judgement). Her reasons are stored in the `note` column of those 12 rows; the 40 original verdicts were not changed (verified: the verdict column is identical to `completed_verdicts.csv` and to the pre-annotation copy).
- **Final result (`docs/results/phase5_handcheck.md`):** initial agreement **28 of 40 = 70% [54%, 83%]**, 12 disagreements; after the second look **checker wrong 0, analysts' codes wrong or missing a label 12, unclear 0** (10 where the codes lacked a label the reader found, 2 where the codes carried a label the reader did not find: H12 Ground Incursion, H27 Fatigue "This was not a fatigue issue"). Where the checker said supported the reading agreed 28 of 30; where it said not supported 0 of 10. The report holds the tables, the interpretation, the limits and the recommendations (the part below the marker is hand-written and survives a new `score`).
- **Caveats that matter for the write-up:** one person did the reading and the second look (not independent); 38 of 40 claims judged "shown" so kappa (-0.09) is uninformative; 30 citations, dev run only; the sheet did not define the labels; the three Ground Incursion cases (H01, H12, H28) are definitional judgement calls (taxiway conflicts vs a formal ground incursion): counting them as unclear would give 9 codes, 0 checker, 3 unclear; the analysts may have had information beyond the narrative; the reading was a short session (about 20 minutes by file timestamps).
- **No change was made to the checker or the classifier**, and none is proposed on the strength of 40 claims from one reader. `verify.py` was not changed (the one-line addition recording the claimed axis and label predates the reading), so the test scoring will use the same checker the hand-check examined.
- Tests: 25 in `tests/test_handcheck.py` (the second-look counts by side and direction, the hand-written section surviving a re-score, and everything earlier). Full suite 323 passed. Not yet committed.
- **Still open in Phase F:** your review of this result, then **D-31** (the conclusion is not written yet, by your instruction).

## Phase G - Final run and write-up (Day 7)

- [x] Confirm with Manya and Mehak that thresholds and rules are frozen and committed. Then run `py scripts/eval_assistant.py --split test --final` **once**.
- [x] `docs/results/phase5_assistant.md`: the setup (what the assistant is made of, which files it reads), the results tables with intervals (citation precision with both readings, refusal accuracy, wrong refusals, by type, wording checks), the hand-check agreement,
  the **failure cases listed plainly** (each failing question, what happened, why), and the limits: only 19.4% of reports have a resolved airport, the latest months are incomplete (filing lag), classifier labels are noisy, forecasts are weak, hgb is not reproducible across machines,
  about 30 test questions give wide intervals, the router is rule-based and was tuned on a small dev set, and `verify.py` was checked on only 30 hand-judged citations. Report negative results as plainly as positive ones.
- [x] Tick Phase 5 in `docs/ROADMAP.md` and `CLAUDE.md` ("Current phase"), and bring the stale status table in `README.md` up to date (it still says Phase 0 complete and Phase 1 in progress). Add the new Phase 5 limits to `docs/KNOWN_LIMITATIONS.md`.
- [x] Run `py -m pytest -q`, then push (`git pull --rebase` first). Tell the team the results file is final so Phase 7 integration can use it.

Done when: the question set is committed, `eval_assistant.py` produces the test results table on real data, the write-up is in `docs/results/`, the roadmap, `CLAUDE.md` and README are updated, and tests pass.

**Gap review of my part (2026-11-15, after the final run).** None of the 5 test failures is in a component I own: T12, T20, T23 and T24 are the router (Mehak, D-30) and T19 is similarity retrieval (Manya, D-29); my forecast evidence, citation checker and evaluation behaved as designed (6 of 6 forecast rows match the pinned file, 0 checker errors, 0 errors). **They are not patched here**: the rules were frozen, the test questions are now spent (a patch scored on them would be tuning on the test), and the components belong to the teammates. What I fixed in my part: two unused imports in `handcheck.py`; the obsolete "open the pull request" box and the D-31 "STARTED" status; and I added `tests/test_phase5_numbers.py` (20 checks), an automatic number audit that fails if a headline figure in the write-up, the decision log or the shared docs stops matching the generated results files (useful for the Phase 8 audit). **What stays open and needs other people:** (1) an independent review of the test questions' gold answers (Parth); (2) a second independent reader for the hand-check; (3) if Manya and Mehak patch the router and retrieval, a new set of held-out questions to score them (the test set cannot be reused); (4) the fair DistilBERT re-run (Parth, D-27) is outside Phase 5.

**Result (2026-11-15):** the final run was done once, after the Phase F commits were pushed (clean tree, commit `80f139f`), with the preflight and the lock: **27 of 30 decisions correct (90%, interval 77% to 100%)**; 17 of 18 answerable answered; 10 of 12 unanswerable refused; 8 of 10 refusals with the tagged reason; 0 errors, 0 checker errors. Wrongly refused T12; wrongly answered T19 and T20; right behaviour with a different reason T23 and T24. Citations 54 supported, 5 not, 5 cannot tell (92% [81%, 100%]); reports 100% by construction, graph edges 13 of 18 (72%), forecast rows 6 of 6; all 7 wording rules passed. `data/processed/assistant/test_run.json` says finished; the test questions are spent and the lock must not be deleted without a written reason in D-31.
- **Files:** `docs/results/phase5_assistant.md` (the write-up: what the assistant is, how it was evaluated, results, dev versus test, failures with their causes, the hand-check, what it does and does not show, limits, recommendations), `docs/results/phase5_assistant_test.md` (generated per-question tables), D-31 final entry in `docs/decisions.md`. `ROADMAP.md`, `CLAUDE.md` (current phase and layout), `README.md` (status table, it was stale since Phase 0) and `KNOWN_LIMITATIONS.md` (items 11 to 15) are updated.
- **Nothing was patched after the test.** The recommendations in the write-up (router phrases, a second check for absent topics, a negation guard, new questions) are future work; the router and retrieval rules stay frozen as scored.
- **Not done, optional:** an independent review of the test questions' gold answers (the plan suggested asking Parth); the write-up lists it as a limit.

---

## Timeline (7 days, finish well before the Dec 10 freeze)

| Day | Phase | Output |
|---|---|---|
| 1 | A, start B | predictions file shared, payload keys agreed, D-31 stub |
| 2 | B | question set committed (dev and test), team told |
| 3-4 | C and D | `forecast_evidence.py`, `verify.py`, tests |
| 5 | E | evaluation harness, first run on dev, failure list to the team |
| 6 | F | 30-citation hand-check, D-31 finished |
| 7 | G | test questions scored once, `phase5_assistant.md`, docs updated |

Daily check-in message: what is done, what is blocked, what you need from whom.

## Blockers and risks for this part

- **Blocks others:** the question set (day 2) and `forecast_evidence.lookup()` (day 4). **Blocked by:** Mehak's `types.py` (day 1), Manya's index and `search()` for real report citations, Mehak's `answer()` for the real evaluation. Use fixtures and a stub meanwhile.
- **Circular checking:** the checker uses the human codes, but graph-edge ACNs come from classifier labels. A low graph score mixes classifier noise with assistant errors; show both readings and use the hand-check to size the noise.
- **Tuning on the test set:** the only protection is the guard and discipline. Do not look at test answers while tuning, and do not change the test file after the freeze without writing why in D-31.
- **Writing questions after seeing outputs:** that biases the question set towards what the assistant already does well. Write them first, from the taxonomy and the series list only.
- **Small sets, wide intervals:** about 30 test questions and 30 hand-checked citations. Say so, and do not read small differences as results.
- **Overclaiming:** no "causes", no series ranking, no forecast without its base rate, no number from synthetic data.
- **Machine differences:** hgb probabilities depend on the machine (D-26). The assistant must read the one pinned file, and the write-up must name it.
- **Environment:** `python` is 3.10 without pandas in this shell; use `py`.

---

# Phase 6 - CSP investigation planner (stretch): Riddhi's part

Plan: `docs/phase6.md`. Decision: **D-35 (2026-11-15): DONE**. I did every part myself (gate, problem definition, candidates and score, solvers and `check`, evaluation and sensitivity, command line, write-up); nothing is needed from Manya, Mehak or Parth. Result: `docs/results/phase6_planner.md` (a method demonstration, no accuracy claimed).

| Step | State (2026-11-15) |
|---|---|
| 6A gate and scope | Done (D-35, GO) |
| 6B problem definition | Done (D-35) |
| 6C candidates and score | Done (`src/ahis/planner/candidates.py`, `scoring.py`) |
| 6D solvers and `check` | Done (`solver.py`, `model.py`; exact searches checked against exhaustive search) |
| 6E comparison, sensitivity | Done (`scripts/evaluate_planner.py`, `phase6_planner_eval.md`) |
| 6F command line, write-up, close D-35 | Done and pushed |

Note: the decision IDs reserved in the Phase 6, 7 and 8 plans clashed with Manya's Phase 5 decisions (D-32 to D-34), so they were renumbered: Phase 6 uses D-35, Phase 7 D-36, Phase 8 D-37.

---

# Phase 7 - Integration and pre-submission: Riddhi did every part

Plan: `docs/phase7.md`. Decision: **D-36 (2026-11-15)**. Done: the demo (`scripts/demo.py`, `docs/DEMO.md`, `docs/demo/transcript.txt`), the report (`docs/REPORT.md`), the number sources and their test (`docs/NUMBERS.md`, `tests/test_phase7_numbers.py`), the fresh-clone test on one machine, the decisions-log audit and the shared-docs pass. **Still open and not mine to settle:** the submission date and hand-in format (Parth or the instructor), a second person's review of the report, the demo on a second machine, The release is tagged `v1.0`. Committed and pushed.

---

# Phase 8 - Final polish: Riddhi did every part

Plan: `docs/phase8.md`. Decision: **D-37 (2026-11-15)**. Done: the number audit by tests, `docs/FUTURE_WORK.md`, `docs/QA_PREP.md`, `docs/REHEARSAL_LOG.md` with the failure drills, the final fresh-clone check and the repository hygiene check. **Still open and needs other people:** a second reader for the numbers and the report, the Q&A cross-reading and two mock rounds, three timed human run-throughs on the machine used on the day, the submission package and its format, and the final freeze.
