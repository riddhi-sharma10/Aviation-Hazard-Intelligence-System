# Phase 3 predictor: does the text signal help? (final write-up)

Result in one sentence: **in this data, Model B (lagged text-classifier factor shares) does not predict elevated airport-region-month
hazard reports any better than Model A+ (lagged raw ASRS report counts) or Model A++ (lagged human-coded factor shares), in the main run or in
any sensitivity run.** This is a negative result and we report it as one. All numbers are from the real data (never synthetic).

Sources: `docs/results/phase3_backtest.md` (main table), `phase4_paired_tests.md` (paired tests), `phase5_sensitivity.md` (variants).
Decisions: D-19 to D-25 in `docs/decisions.md`. Code: `src/ahis/forecasting/`, scripts `build_dataset.py`, `build_features.py`,
`run_forecast.py`, `run_paired_tests.py`, `run_sensitivity.py`.

## What was predicted

- **Series:** FAA region x hazard category. Six regions (Eastern, Great Lakes, Northwest Mountain, Southern, Southwest, Western-Pacific) and four
  categories give **16 viable series** (project minimum 15, so only just above it). Alaskan (no viable series) and Other (a catch-all bucket of
  airports outside our region table, with no weather station) are left out so that all four models are fitted on the same rows with real weather (D-19).
- **Target (D-4, unchanged):** a month is *elevated* if its report count is above the mean plus one standard deviation of the previous 12 months.
- **Test period:** 2024-01 to 2026-05, 29 months, 457 series-months, **109 elevated** (base rate 0.239). Training and tuning never see these months.

## Models, all on the same 1,334 rows and the same folds

| Group | Features |
|---|---|
| A | weather and traffic through month t-1, month-of-year (18 features) |
| A+ | A plus lagged raw ASRS counts of the same series and the region total (23) |
| A++ | A+ plus lagged human-coded factor shares (the control for "the analysts' codes already carry it") |
| B | A+ plus lagged text-classifier factor shares |

Anything built from ASRS uses data up to t-7 (6-month filing lag, D-8). Logistic regression and gradient boosting, same small grid for every group,
chosen on 2023 by Brier score. Rolling origin: one model per test month, trained only on months up to t-7 (embargo 6, D-21). The comparison that
matters is **B vs A+** (and B vs A++). B vs A alone would prove nothing, because A+ already gets the information that raw counts carry.

## Main results (test period; 95% interval from a bootstrap over whole test months)

| model | group | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|---|
| logreg | A | 0.246 [0.194, 0.339] | 0.504 [0.421, 0.587] | 0.187 [0.157, 0.218] |
| logreg | A+ | 0.286 [0.209, 0.394] | 0.555 [0.478, 0.638] | 0.184 [0.158, 0.210] |
| logreg | A++ | 0.258 [0.196, 0.354] | 0.526 [0.452, 0.597] | 0.185 [0.159, 0.214] |
| logreg | B | 0.254 [0.184, 0.338] | 0.502 [0.418, 0.589] | 0.186 [0.159, 0.213] |
| hgb | A | 0.273 [0.222, 0.350] | 0.560 [0.513, 0.610] | 0.185 [0.157, 0.214] |
| hgb | A+ | 0.264 [0.208, 0.348] | 0.543 [0.472, 0.613] | 0.187 [0.159, 0.217] |
| hgb | A++ | 0.271 [0.201, 0.390] | 0.561 [0.480, 0.645] | 0.184 [0.159, 0.211] |
| hgb | B | 0.261 [0.189, 0.353] | 0.526 [0.441, 0.601] | 0.186 [0.161, 0.214] |
| train base rate (no model) | | 0.219 [0.176, 0.275] | 0.463 [0.402, 0.528] | 0.190 [0.158, 0.222] |

The base rate of the test period is 0.239, so a score with no skill has PR-AUC about 0.24. **Every model is only slightly above that**
(PR-AUC 0.25 to 0.29, ROC-AUC 0.50 to 0.56) and every interval overlaps every other. The Brier scores (0.184 to 0.187) are barely better than the
no-model train base rate (0.190), and not better than a constant that already knew the test base rate (0.239 x 0.761 = 0.182). In plain terms: **none of
these models forecasts elevated months well**, so there was little for a text signal to add to.

## B vs A+ and B vs A++ (paired, same test months for both models)

Difference of the pooled metric, first model minus second, 95% interval. For Brier a negative number means the first model is better. Primary metric Brier,
chosen before B was run (D-22).

| model | comparison | Brier difference | PR-AUC difference | reading |
|---|---|---|---|---|
| logreg | B vs A+ | +0.0015 [-0.0074, 0.0109] | -0.0325 [-0.0911, 0.0181] | no detectable difference |
| hgb | B vs A+ | -0.0009 [-0.0075, 0.0060] | -0.0033 [-0.0585, 0.0398] | no detectable difference |
| logreg | B vs A++ | +0.0010 [-0.0033, 0.0049] | -0.0035 [-0.0697, 0.0417] | no detectable difference |
| hgb | B vs A++ | +0.0022 [-0.0038, 0.0092] | -0.0102 [-0.0696, 0.0400] | no detectable difference |

All 16 paired comparisons (including the context pairs A+ vs A and A++ vs A+) have an interval that contains 0. The Brier intervals are about
plus or minus 0.01 wide, so only a gain larger than roughly 0.01 (about 5% of the 0.18 Brier score) could have been seen.

## Sensitivity

| variant | series | test positives | B vs A+ Brier, logreg | B vs A+ Brier, hgb | conclusion vs main |
|---|---|---|---|---|---|
| main | 16 | 109 | +0.0015 [-0.0074, 0.0109] | -0.0009 [-0.0075, 0.0060] | |
| k_sd 1.5 | 16 | **62** | -0.0016 [-0.0083, 0.0053] | +0.0013 [-0.0040, 0.0056] | same |
| embargo 1 (less conservative) | 16 | 109 | +0.0005 [-0.0079, 0.0097] | +0.0046 [-0.0007, 0.0103] | same |
| Other included, no weather | 21 | 143 | **+0.0116 [+0.0024, +0.0213]** | +0.0006 [-0.0046, 0.0056] | logreg: B **worse** than A+; hgb same |

15 of the 16 headline cells (4 variants x 2 model families x Brier and PR-AUC) read "no detectable difference". Nowhere does B beat A+. The one change
goes against B. A check showed that loss is on the six regions' rows, not on Other's own rows. We do not know why. One untested idea: Other has no rows in the
share table, so in A++ and B its rows carry a `shares_missing` flag that acts as an "is Other" marker that A+ lacks. It is one cell among many with no
correction for multiple looks, so it should not be over-read in either direction.

## What this shows, and what it does not

- It shows that, with this reader (TF-IDF + logistic regression, D-16), these features and this amount of data, we found no detectable benefit from adding the
  text-classifier signal on top of raw counts or human codes. We also found none from lagged counts or shares on top of weather, traffic and seasonality.
- It does **not** show that the text signal carries no information, or that elevated months cannot be forecast. With 109 positives the test could only
  detect large effects. A better reader, finer geography, or more data could change the answer.
- Associations only. Nothing here is a causal claim.

## Limits, stated plainly

- **Few positives:** 109 elevated test months (62 at k_sd 1.5, below the project minimum of 75, so that run is a direction check only). Hyperparameters were chosen on
  2023 with only 38 positives.
- **Weather is one airport per region.** Each region's weather is one airport's weather standing in for the whole region (one station per region). That is a
  known limitation and probably weakens the weather features.
- **Series just above the minimum:** 16 series against a minimum of 15. Alaskan and Other were dropped (D-19), and the Other check could not test the text
  signal, because Other has no shares.
- **Thin shares:** the typical region-month has only about 6 reports (maximum 57), so the factor shares are noisy. Report volume also dropped sharply from 2020
  and recovered only partly, so counts partly track filing volume.
- **Label noise:** the text classifier reaches micro F1 of about 0.69 on contributing factors and 0.50 on human factors against human codes, which are themselves
  noisy. Out-of-fold labels (D-17) keep train and test honest, but the signal is weaker than the analysts' own codes.
- **Region pooling and one split:** series are pooled into one model per fold, and there is a single test period. We did not correct for the several comparisons we made.
- **Only 19.4% of reports have a resolved airport**, so the series use that subset.

## Where things are (for the assistant and demo work)

- Test predictions: `data/processed/forecast/predictions.csv` (gitignored, regenerate with `python scripts/run_forecast.py --include-b`). Columns: `region, category,
  month, target, prob, model, group`; `model` is `logreg` or `hgb`, `group` is `A`, `A+`, `A++` or `B`. Variants: `predictions_ksd15.csv`, `predictions_emb1.csv`, `predictions_other.csv`.
- Features: `data/processed/forecast/features.csv`; dataset: `dataset.csv`.

## Per-series view (hand-off for the demo; **not a reliable ranking**)

The plan asked for the strongest and weakest series. This is the information, with the reason it should not be presented as a finding. PR-AUC per series, Model A+
(the control, so no model that includes the text signal is favoured), both model families, sorted by the gradient-boosting score:

| region | category | test months | positives | base rate | PR-AUC hgb A+ | PR-AUC logreg A+ |
|---|---|---|---|---|---|---|
| Southwest | procedural_deviation | 29 | 7 | 0.24 | 0.54 | 0.44 |
| Great Lakes | procedural_deviation | 29 | 9 | 0.31 | 0.43 | 0.56 |
| Great Lakes | airspace_atc_conflict | 28 | 7 | 0.25 | 0.39 | 0.52 |
| Northwest Mountain | altitude_track_deviation | 27 | 5 | 0.19 | 0.37 | 0.48 |
| Southern | airspace_atc_conflict | 29 | 8 | 0.28 | 0.37 | 0.46 |
| Eastern | procedural_deviation | 29 | 8 | 0.28 | 0.36 | 0.29 |
| Eastern | altitude_track_deviation | 29 | 6 | 0.21 | 0.34 | 0.23 |
| Eastern | airspace_atc_conflict | 29 | 8 | 0.28 | 0.34 | 0.27 |
| Northwest Mountain | airspace_atc_conflict | 29 | 7 | 0.24 | 0.32 | 0.21 |
| Northwest Mountain | procedural_deviation | 29 | 6 | 0.21 | 0.31 | 0.39 |
| Western-Pacific | altitude_track_deviation | 29 | 8 | 0.28 | 0.31 | 0.71 |
| Western-Pacific | airspace_atc_conflict | 29 | 6 | 0.21 | 0.26 | 0.30 |
| Western-Pacific | runway_ground_safety | 29 | 6 | 0.21 | 0.25 | 0.18 |
| Southwest | airspace_atc_conflict | 25 | 6 | 0.24 | 0.22 | 0.30 |
| Southern | procedural_deviation | 29 | 7 | 0.24 | 0.21 | 0.31 |
| Western-Pacific | procedural_deviation | 29 | 5 | 0.17 | 0.19 | 0.33 |

Highest by gradient boosting: Southwest procedural deviation, Great Lakes procedural deviation, Great Lakes airspace/ATC conflict. Lowest: Western-Pacific procedural deviation,
Southern procedural deviation, Southwest airspace/ATC conflict. **Do not present these as strongest or weakest series.** Each series has only 5 to 9 positives in 25 to 29
months, so one or two months can swing its PR-AUC by 0.2 or more, and the two model families disagree (Spearman rank correlation between their per-series scores is 0.41;
for example Western-Pacific altitude/track deviation is 0.31 for gradient boosting and 0.71 for logistic regression). No interval is given per series because
none would be meaningful at this size. A demo should show the pooled results, or a forecast as a probability next to its base rate.
