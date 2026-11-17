# Phase 4 summary: supporting modules (autoencoder feature and robustness audit)

Real data only. Details: `phase4_autoencoder.md` (made by `scripts/run_autoencoder.py`) and `phase4_robustness.md`
(made by `scripts/run_robustness.py`). Both are free and run on a laptop CPU in about two minutes.

## 1. Autoencoder anomaly score as an extra feature: no detectable gain
- Feature: reconstruction error of a small autoencoder (8-3-8, sklearn) on each region-month's weather and traffic
  (z-scored per region, plus month of year). Fitted on an expanding window of earlier months only, then lagged one
  month like the other weather and traffic features (D-8). Scores exist from 2020-01 (84% of model rows).
- Ablation: A, A+ and B, each with and without the score, same rows, folds, embargo and grid as Phase 3. A group and
  its `_ae` twin use the same hyperparameters, so they differ only in the one column.
- Result: the score changed nothing detectable. Brier differences are at most 0.002 in size and 11 of the 12 ablation intervals include 0. The one exception is HistGradientBoosting A+_ae vs A+ (Brier +0.0018, 95% interval [+0.0004, +0.0034],
  i.e. slightly worse); with 12 ablation tests that is not a finding. The score alone ranks elevated test months at
  ROC-AUC 0.516 (0.5 is no signal), so it carries almost no information about elevated months on its own either.
- Same conclusion as Phase 3: on this small, noisy data, extra signals do not beat weather, traffic and seasonality
  detectably; every model stays close to the 0.239 base rate. B_ae vs A+_ae is also a tie.
- Caution found on the way: the HistGradientBoosting rows are not reproducible across machines. The validation scores
  of depth 2 and depth 3 differ by about 0.001, so a different sklearn build or CPU can pick the other setting and
  move that model's test PR-AUC by about 0.03 (our A+ hgb: 0.293 here vs 0.264 in `phase3_backtest.md`). The
  logistic-regression rows match exactly. None of the conclusions changes, but quote hgb numbers with that caveat.

## 2. Robustness audit of the TF-IDF reader (200 dev reports): small but real label instability
Edits that should not change the labels: reword (plain synonyms), entities (runway numbers, 5-letter fix names), typos
(about 5% of longer words), and all three together. Flip rate = share of reports whose predicted label set changed.

| axis | reword | entities | typos | all three |
|---|---|---|---|---|
| anomaly | 0.085 | 0.010 | 0.045 | 0.120 |
| contributing_factor | 0.125 | 0.015 | 0.120 | 0.150 |
| primary_problem | 0.050 | 0.000 | 0.015 | 0.040 |
| human_factor | 0.200 | 0.015 | 0.185 | 0.250 |

- About 1 report in 8 changes its contributing-factor labels and 1 in 4 changes its human-factor labels under the
  combined edits; the mean is a fraction of one label per report (0.13 to 0.28 single-label edits).
- Swapping runway numbers and waypoint names is nearly harmless (at most 1.5%), as it should be. Typos and synonyms
  cause the flips, which fits a bag-of-words model: a changed word is a different feature.
- Effect on accuracy vs the ASRS codes (micro F1, perturbed minus original): within about 0.01 on anomaly,
  contributing_factor and human_factor (contributing_factor -0.009 to -0.012, borderline). primary_problem moves up by
  +0.03 to +0.04 (interval excludes 0). We read that as noise in an argmax decision on a near-tie, not as a robustness
  gain.
- Honest limits: rule-based edits on 200 reports, one reader, not adversarial; "all" changed 98% of narratives with
  sensible edits but we did not check each one by hand. Human_factor labels are the least stable axis, matching its
  lowest F1 in Phase 1: the same axis is both the noisiest in the analysts' codes and the least stable under rewording.
- Not tested: the fine-tuned DistilBERT (it was trained on Colab; its weights are not in the repo), so the audit covers
  the reader that is actually used downstream.
