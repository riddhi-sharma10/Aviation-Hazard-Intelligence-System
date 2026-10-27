# Phase 2 labelling check (TF-IDF, out-of-fold)

51,319 reports labelled. Cells are **micro F1 / macro F1** (macro over labels with gold support) against the human ASRS codes. Train reports are labelled by a model that never saw their month block (5 contiguous month blocks); val and test by a model fitted on all of train.

| slice | n | anomaly | contributing_factor | primary_problem | human_factor |
|---|---|---|---|---|---|
| train, out-of-fold (what the predictor sees) | 32308 | 0.789 / 0.621 | 0.691 / 0.387 | 0.614 / 0.244 | 0.500 / 0.412 |
| train, in-sample (what we avoided) | 32308 | 0.919 / 0.844 | 0.898 / 0.827 | 0.896 / 0.757 | 0.797 / 0.832 |
| val (thresholds tuned here, slightly optimistic) | 4591 | 0.803 / 0.656 | 0.716 / 0.363 | 0.657 / 0.274 | 0.524 / 0.423 |
| test, all 2024+ reports | 14420 | 0.765 / 0.646 | 0.688 / 0.357 | 0.676 / 0.271 | 0.496 / 0.384 |
| test, the 500-report eval set | 500 | 0.760 / 0.634 | 0.684 / 0.390 | 0.692 / 0.413 | 0.529 / 0.436 |

Phase 1 reference (500-report eval set, micro F1): anomaly 0.760, contributing_factor 0.685, primary_problem 0.692, human_factor 0.530 (docs/results/phase1_f1_table.md).

How to read it: the out-of-fold train row should sit close to the held-out rows. The in-sample row shows the inflation we avoided; if the out-of-fold row were as high as the in-sample row, something would be leaking.
