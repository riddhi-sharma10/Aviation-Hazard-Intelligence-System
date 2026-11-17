# Numbers in docs/REPORT.md and where each comes from

One row per figure quoted in the report: the figure exactly as it is written there, the file it comes from, and what it is. `tests/test_phase7_numbers.py` checks that every figure appears in `docs/REPORT.md` and in its source file, so a number that moves in a results file fails the test. Phase 8 audits this list again by hand.

| number | source | what it is |
|---|---|---|
| 51,322 | docs/decisions.md | ASRS reports cleaned (D-2e) |
| 51,319 | docs/results/phase5_retrieval.md | reports indexed for the assistant |
| 19.4% | docs/results/phase3_forecast.md | share of reports with a resolved airport |
| 1 of 600 | docs/KNOWN_LIMITATIONS.md | viable series at the first, airport-level go/no-go |
| 0.456 | docs/results/phase1_f1_table.md | prevalence baseline, anomaly micro F1 |
| 0.533 | docs/results/phase1_f1_table.md | prevalence baseline, contributing factor |
| 0.336 | docs/results/phase1_f1_table.md | prevalence baseline, primary problem |
| 0.399 | docs/results/phase1_f1_table.md | prevalence baseline, human factor |
| 0.495 | docs/results/phase1_f1_table.md | keyword rules, anomaly |
| 0.359 | docs/results/phase1_f1_table.md | keyword rules, contributing factor |
| 0.284 | docs/results/phase1_f1_table.md | keyword rules, primary problem and human factor |
| 0.722 | docs/results/phase1_f1_table.md | DistilBERT, anomaly |
| 0.692 | docs/results/phase1_f1_table.md | DistilBERT contributing factor; TF-IDF primary problem |
| 0.720 | docs/results/phase1_f1_table.md | DistilBERT, primary problem |
| 0.498 | docs/results/phase1_f1_table.md | DistilBERT, human factor |
| 0.725 | docs/results/phase1_f1_table.md | DistilBERT fair run, anomaly |
| 0.700 | docs/results/phase1_f1_table.md | DistilBERT fair run, contributing factor |
| 0.716 | docs/results/phase1_f1_table.md | DistilBERT fair run, primary problem |
| 0.508 | docs/results/phase1_f1_table.md | DistilBERT fair run, human factor |
| -0.035 | docs/results/phase1_f1_table.md | paired bootstrap, DistilBERT fair run minus TF-IDF, anomaly micro F1 |
| +0.015 | docs/results/phase1_f1_table.md | same, contributing factor micro F1 |
| +0.024 | docs/results/phase1_f1_table.md | same, primary problem micro F1 |
| -0.022 | docs/results/phase1_f1_table.md | same, human factor micro F1 |
| 0.04 | docs/results/phase1_f1_table.md | p value of the human factor difference (0.040 in the table) |
| +0.032 | docs/results/phase1_f1_table.md | same pair, contributing factor macro F1 |
| 0.014 | docs/results/phase1_f1_table.md | p value of the contributing factor macro difference |
| 0.727 | docs/results/phase1_f1_table.md | from-scratch Transformer (small), anomaly micro F1 |
| 0.666 | docs/results/phase1_f1_table.md | same, contributing factor |
| 0.682 | docs/results/phase1_f1_table.md | same, primary problem |
| 0.504 | docs/results/phase1_f1_table.md | same, human factor |
| 0.723 | docs/results/phase1_f1_table.md | from-scratch Transformer (base), anomaly |
| 0.679 | docs/results/phase1_f1_table.md | same, contributing factor |
| 0.662 | docs/results/phase1_f1_table.md | same, primary problem |
| 0.497 | docs/results/phase1_f1_table.md | same, human factor |
| -0.034 | docs/results/phase1_f1_table.md | paired, small from-scratch Transformer minus DistilBERT, contributing factor micro F1 |
| -0.033 | docs/results/phase1_f1_table.md | same pair, primary problem micro F1 |
| -0.032 | docs/results/phase1_f1_table.md | paired, small from-scratch Transformer minus TF-IDF, anomaly micro F1 |
| -0.026 | docs/results/phase1_f1_table.md | same pair, human factor micro F1 |
| 0.760 | docs/results/phase1_f1_table.md | TF-IDF, anomaly |
| 0.685 | docs/results/phase1_f1_table.md | TF-IDF, contributing factor |
| 0.530 | docs/results/phase1_f1_table.md | TF-IDF, human factor |
| 0.765 | docs/results/phase2_labelling_check.md | out-of-fold labels on the 2024+ test split, anomaly |
| 0.688 | docs/results/phase2_labelling_check.md | same, contributing factor |
| 0.676 | docs/results/phase2_labelling_check.md | same, primary problem |
| 0.496 | docs/results/phase2_labelling_check.md | same, human factor |
| 0.812 | docs/decisions.md | TF-IDF on the 200 dev reports, anomaly (D-14) |
| 0.725 | docs/decisions.md | same, contributing factor |
| 0.499 | docs/decisions.md | same, human factor |
| 0.564 | docs/decisions.md | LLM structured prompt, dev anomaly (lowest LLM style) |
| 0.667 | docs/decisions.md | LLM few-shot prompt, dev anomaly (highest LLM style) |
| 0.588 | docs/decisions.md | LLM structured prompt, dev contributing factor |
| 0.615 | docs/decisions.md | LLM zero-shot prompt, dev contributing factor |
| 0.397 | docs/decisions.md | LLM structured prompt, dev human factor |
| 0.447 | docs/decisions.md | LLM few-shot prompt, dev human factor |
| 5.7 labels | docs/results/phase1_llm_writeup.md | labels per report from the LLM |
| 7.7 | docs/results/phase1_llm_writeup.md | labels per report from the analysts |
| 765 directed edges | docs/results/phase2_search_comparison.md | graph in the Phase 2 search comparison |
| 762 | docs/results/phase5_assistant.md | edges in the graph file the assistant uses |
| 6.4 | docs/results/phase2_search_comparison.md | mean nodes expanded, A* with landmarks |
| 25.2 | docs/results/phase2_search_comparison.md | mean nodes expanded, Dijkstra |
| 0.239 | docs/results/phase3_forecast.md | base rate of elevated months in the test period |
| 457 | docs/results/phase3_forecast.md | test series-months |
| 109 | docs/results/phase3_forecast.md | elevated test series-months |
| 0.190 | docs/results/phase3_forecast.md | Brier score of the no-model train base rate |
| 0.25 to 0.29 | docs/results/phase3_forecast.md | PR-AUC range over all models |
| 0.184 to 0.187 | docs/results/phase3_forecast.md | Brier range over all models |
| +0.0015 [-0.0074, 0.0109] | docs/results/phase3_forecast.md | B vs A+, Brier difference, logistic regression |
| -0.0009 [-0.0075, 0.0060] | docs/results/phase3_forecast.md | B vs A+, Brier difference, gradient boosting |
| +0.0116 [+0.0024, +0.0213] | docs/results/phase3_forecast.md | Other-included variant, B vs A+, logistic regression |
| 15 of the 16 | docs/results/phase3_forecast.md | headline sensitivity cells with no detectable difference |
| 62 at k_sd 1.5 | docs/results/phase3_forecast.md | test positives at k_sd 1.5 |
| 0.41 | docs/results/phase3_forecast.md | rank correlation of per-series scores between model families |
| 0.001 | docs/results/phase4_summary.md | validation-score gap between the two gradient-boosting depth settings |
| 0.03 | docs/results/phase4_summary.md | resulting move in test PR-AUC |
| 0.002 | docs/results/phase4_summary.md | largest Brier difference from the autoencoder score |
| 0.01 | docs/results/phase3_forecast.md | smallest Brier gain the test could have seen |
| 0.05 | docs/results/phase2_search_comparison.md | minimum conditional probability for a graph edge |
| 0.24 | docs/results/phase3_forecast.md | PR-AUC of a model with no skill |
| 0.50 | docs/results/phase3_forecast.md | classifier micro F1 on human factors (about) |
| 0.69 | docs/results/phase3_forecast.md | classifier micro F1 on contributing factors (about) |
| 0.516 | docs/results/phase4_summary.md | autoencoder score alone, ROC-AUC on elevated months |
| 0.150 | docs/results/phase4_summary.md | flip rate, contributing factor, all edits |
| 0.250 | docs/results/phase4_summary.md | flip rate, human factor, all edits |
| 0.244 | docs/results/phase4_expert_baseline.md | expert-system baseline, PR-AUC |
| 0.305 | docs/results/phase4_expert_baseline.md | expert baseline, elevated rate at the LOW rule level |
| 0.261 | docs/results/phase4_expert_baseline.md | expert baseline, elevated rate at the HIGH rule level |
| 0.508 | docs/results/phase4_subgroups.md | primary problem micro F1, reports with an identified airport |
| 0.700 | docs/results/phase4_subgroups.md | primary problem micro F1, reports without an identified airport |
| 0.416 | docs/results/phase4_subgroups.md | human factor micro F1, shortest quarter of narratives |
| 0.534 | docs/results/phase4_subgroups.md | human factor micro F1, longest quarter of narratives |
| 0.088 | docs/results/phase4_evidence.md | mean fall in a label's probability when its evidence sentence is removed |
| 0.015 | docs/results/phase4_evidence.md | same, when one random sentence is removed |
| 0.706 | docs/results/phase4_evidence.md | ROC-AUC of the support score for right against wrong labels |
| 0.002 | docs/results/phase4_evidence.md | largest change in micro F1 from filtering labels by support |
| 27 of 30 | docs/results/phase5_assistant.md | assistant test decisions correct |
| 17 of 18 | docs/results/phase5_assistant.md | answerable questions answered |
| 10 of 12 | docs/results/phase5_assistant.md | unanswerable questions refused |
| 54 of 59 | docs/results/phase5_assistant.md | citations supported by the analysts' codes |
| 35 of 35 | docs/results/phase5_assistant.md | report citations supported |
| 13 of 18 | docs/results/phase5_assistant.md | graph-edge citations supported |
| 6 of 6 | docs/results/phase5_assistant.md | forecast rows supported |
| 77% to 100% | docs/results/phase5_assistant.md | interval on the 90% decision accuracy |
| 30% | docs/results/phase5_handcheck.md | claims where the codes and a reading of the narrative differ |
| 18 of 29 | docs/results/phase6_planner.md | months greedy is optimal under tight limits |
| 20 of 29 | docs/results/phase6_planner.md | months greedy is optimal under region-tight limits |
| about 165,000 | docs/results/phase6_planner.md | nodes of plain backtracking at the default limits |
| 28 of 145 | docs/KNOWN_LIMITATIONS.md | chosen planner items elevated afterwards |
| 117 of 436 | docs/KNOWN_LIMITATIONS.md | all planner candidates elevated afterwards |

Numbers written as words or as plain counts (for example "49 labels", "16 series", "29 months", "30 test questions") come from the same files and are repeated in the tables above or in the results files cited in the report.

## Verification status (Phase 8A, 2026-11-15)

- **Every row above** is checked by `tests/test_phase7_numbers.py` against the report and its source file. Every decimal in the report must have a row. Every figure in the README, `docs/DEMO.md`, `docs/QA_PREP.md` and `docs/FUTURE_WORK.md` must appear in a results file, the decision log, the limitations or the saved demo transcript.
- **Recomputed from the saved files, not just read** (`tests/test_headline_numbers.py`, skipped when the gitignored data is absent): 457 test series-months, 109 elevated, base rate 0.239; the B minus A+ Brier differences +0.0015 and -0.0009; the Brier range 0.184 to 0.187; the graph's 49 labels and 762 edges; the 51,322 cleaned reports; the assistant's 17 of 18 answered and 10 of 12 refused on the test questions. All agree with the report.
- **Not yet done:** a second person re-reading each row from its source (the plan asks for someone other than the author). Until that happens the rows are checked by tests and by the author only.
- **Known traps, handled:** the old 118 positives and 17 series are marked superseded in D-2e (the report quotes 109 and 16); 765 versus 762 edges are both quoted and explained (D-28); gradient-boosting numbers come from the pinned predictions file (D-26); per-series figures are not quoted as a ranking; intervals carry their level (95%).
