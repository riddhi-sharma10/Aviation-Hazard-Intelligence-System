# Q&A preparation: hard questions and honest answers

Written for the four team members before the viva. Each answer is short enough to say aloud, with its source. Numbers come from `docs/NUMBERS.md`. First drafts by Riddhi for every area: each teammate should read all of them, correct their own area, and say so in the log at the end. Nothing here was rehearsed with other people yet.

## The twelve questions

**1. Why did TF-IDF beat the LLM, and what exactly was tested?**
One LLM (Claude Sonnet 4.6) was tested on the 200 dev reports from 2023 with three prompt styles and a verification pass, against the same analyst codes as the baselines. TF-IDF with logistic regression won on every axis (dev micro F1 0.812, 0.725 and 0.499 on anomaly, contributing factor and human factor, against at most 0.667, 0.615 and 0.447 for the LLM). The LLM is precise but under-labels (5.7 labels per report against 7.7 from analysts) because it does not know the analysts' coding conventions, which a classifier learns from 32,000 coded reports. What this does **not** show: it was one model, prompt version 1, 200 reports, never the 500-report eval set. A prompt that teaches the conventions was drafted but never run. Source: D-14, `phase1_llm_writeup.md`.

**2. Why does Model B not beat A+, and what does that mean? Does it prove the text signal is empty?**
No, it does not prove that. B adds lagged text-classifier factor shares to A+, which already has lagged raw counts. All 16 paired B-minus-A+ comparisons have an interval containing zero, in the main run and the sensitivity runs. The test could only see a Brier gain larger than about 0.01 (109 test positives), and every model sits only slightly above the base rate 0.239, so there was little to add to. The right wording is "we found no detectable gain". Source: `phase3_forecast.md`, D-23, D-25.

**3. How did you prevent future leakage?**
Weather and traffic enter through month t-1, ASRS-derived features through t-7 (the 6-month filing lag, D-8), the target uses the previous 12 months only (D-4), and the backtest is rolling-origin with an embargo of 6 months, never a random split. Tests enforce it: `tests/test_features_leakage.py` includes a test that fails when a lag is deliberately broken, and `test_flags_never_use_the_future` and `test_rolling_origin_with_embargo_never_leaks` cover the target and the folds. The planner's baseline excludes the month itself and a test checks that.

**4. Why FAA regions and only 16 series? Why were Alaskan and Other dropped?**
At airport level only 1 of 600 series was viable, so airports were pooled into FAA regions with lowered thresholds (D-4, D-2e). That gives 16 viable series against a minimum of 15, which is a weakened pass and we say so. Alaskan has no viable series. Other is the bucket of reports with no identifiable airport, so it has no weather; it is left out so that all four models run on the same rows, and a sensitivity run with it (without weather) did not help B (D-19, D-24).

**5. One weather station per region: does that bias the comparison?**
It limits absolute forecast quality, but it affects A, A+, A++ and B alike because all contain A, so it does not bias B versus A+. Fixing it needs a new download (`FUTURE_WORK.md` item 4). Source: KNOWN_LIMITATIONS 2.

**6. What is the target, and why past data only? What if the threshold changes?**
A series-month is elevated if its count is above the mean plus one standard deviation of the previous 12 months, so it can be computed at the time and never uses the future (D-4). At 1.5 standard deviations only 62 test positives remain, below the project minimum of 75, so that run is a direction check and the conclusion was the same.

**7. Is the graph causal? Why is it dense?**
No. Edges come from co-occurrence of classifier labels on the same reports, so it shows association; we do not claim causal discovery. It is dense (765 edges in the search comparison, 762 in the graph the assistant uses) because 49 labels co-occur heavily on real reports, even after the lift filter (D-28). A* matches Dijkstra's cost on all 50 test queries while expanding fewer nodes (6.4 against 25.2 on average). The real value of the graph is the supporting reports on each edge, not the path length.

**8. How is the assistant grounded? What does it refuse? How do you know a citation supports the claim?**
It retrieves reports with local embeddings, answers from fixed templates, and cites ACNs and graph paths; no LLM. It refuses when too few reports are similar enough, for rankings, for dropped regions and out-of-range months, and for labels outside the taxonomy. Each citation is checked against the analysts' human codes: report citations are 100% supported by construction (the filter uses the same codes), graph edges 13 of 18 (72%), forecast rows 6 of 6. The circularity caveat: that check is against noisy codes, not the narrative; in a one-reader hand-check of 40 claims the codes and the narrative differed on 30%, so "not supported" means "not in the codes". Source: `phase5_assistant.md`.

**9. Why is the gradient-boosting result different on another machine? Which file did you use?**
The validation scores of two depth settings differ by about 0.001, so another machine can pick the other setting and move test PR-AUC by about 0.03; logistic regression reproduces exactly. We quote one pinned predictions file (`predictions_phase3_pinned.zip`, hash recorded in D-31). Conclusions do not change. Source: D-26, KNOWN_LIMITATIONS 4.

**10. What did the zero-expense rule change, and what did it cost the project?**
It meant no LLM beyond the one finished experiment (D-15). Bulk labelling, the graph, Model B's signal and the assistant use free trained or local models, and the assistant uses templates instead of generated text. The cost: we could not test the LLM on the eval set or at scale, nor a better prompt, and the assistant's wording is rigid. The benefit: the whole project reruns on a laptop for free.

**11. What would you do with more time or data?**
`docs/FUTURE_WORK.md`: the fair DistilBERT re-run, the human ceiling estimate, a multi-station weather average, finer geography or more months, new assistant questions with router fixes, and real inputs for the planner.

**12. What failed, and what would you not claim?**
Failed or weak: B does not beat A+; forecasts are near the base rate; the autoencoder adds nothing; the graph is dense; the assistant got 27 of 30 test decisions right and three wrong (a causal question refused because of the phrase "the reason for", a submarine question answered with seaplane reports, a request for a pilot's name answered) and none was patched after the test. We would not claim: that the text signal is empty, that anything is causal, that any series is strongest or weakest, that the planner is validated, that a Transformer cannot beat TF-IDF, or that results from the fair re-run or the ceiling exist.

## Likely follow-ups

- *"Why report a negative result?"* The question was the point; B versus A+ is a fair test of it and the answer is "no detectable gain" with a stated power limit.
- *"Is 27 of 30 a good score?"* It is a small set written by the person who built the evaluation, scored once (interval 77% to 100%); the failures are listed in the write-up.
- *"Does the demo show real data?"* Yes, every step reads real ASRS data; synthetic data is only in tests and never in a number we report.
- *"Who did what?"* Each decision in `docs/decisions.md` names its owner in the heading (for example D-17 Manya, D-18 Mehak, D-19 to D-25 Riddhi, D-26 to D-28 Parth, D-29 Manya, D-30 Mehak, D-31 Riddhi, D-35 and D-36 Riddhi). Each person should be able to explain the others' parts at a high level.

## Opening one-minute summary

"Aviation safety reports hold detail in free text, but hazard forecasting mostly uses weather and traffic. We asked whether a signal read out of the report text helps predict which airport regions will see elevated hazard reporting, once the count of past reports is already known. We built a reader that labels reports, a knowledge graph searched with A*, a forecaster comparing four models, and an assistant that cites the reports it uses, all at zero cost. The honest result is a negative one: the text signal gave no detectable gain over raw counts, and every model is only slightly better than the base rate. We report that plainly, with the limits of what our test could see."

## Closing slide (what worked, what did not, what next)

- **Worked:** a free TF-IDF reader that beat the LLM we tested; A* that matches Dijkstra with fewer expansions; an assistant that cites and refuses; a leakage-safe backtest.
- **Did not:** the text signal over raw counts; weak forecasts; a dense graph; three wrong assistant decisions on the test.
- **Next:** `docs/FUTURE_WORK.md`.

## Cheat sheet: the numbers, with sources

| number | meaning | source |
|---|---|---|
| 51,322 / 19.4% | reports cleaned / share with a resolved airport | decisions.md (D-2e), phase3_forecast.md |
| 16 series, 457 rows, 109 positives, base rate 0.239 | the predictor's test | phase3_forecast.md |
| +0.0015 and -0.0009 | B minus A+ Brier, logistic regression and gradient boosting | phase3_forecast.md (recomputed from predictions.csv by `tests/test_headline_numbers.py`) |
| 0.760 / 0.530 | TF-IDF micro F1, anomaly / human factor, eval set | phase1_f1_table.md |
| 27 of 30; 54 of 59; 13 of 18 | assistant decisions; citations supported; graph citations supported | phase5_assistant.md |
| 6.4 vs 25.2 | nodes expanded, A* with landmarks vs Dijkstra | phase2_search_comparison.md |
| 28 of 145 vs 117 of 436 | planner hindsight check: chosen vs all candidates | KNOWN_LIMITATIONS 16, D-35 |

## Mock rounds (not done)

Round 1 (inside the team) and round 2 (someone who has not read the report) have not been held. Log the questions that went badly here and improve those answers.

| date | who asked | question | went badly? | fix |
|---|---|---|---|---|
| | | | | |
