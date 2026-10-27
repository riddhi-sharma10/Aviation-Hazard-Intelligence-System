# Phase 2 + Phase 3 work plan (three people, in parallel)

Phase 1 is done. The reader for everything below is **TF-IDF + logistic regression** (D-16).
Rules that apply to everyone: **zero cost, no LLM calls (D-15)**, no future leakage (CLAUDE.md), never report
numbers from synthetic data, never tune on `configs/eval_sets/eval_acns.txt`, write every decision in
`docs/decisions.md` with the reason and date, `python3 -m pytest -q` must pass before every commit.

| Person | Who | Workstream | Phase | Main deliverable |
|---|---|---|---|---|
| **P1** | **Manya** | Labeller + trend tables | 2 | `labels_long.csv`, `region_month_shares.csv` |
| **P2** | **Mehak** | Knowledge graph + A* | 2 | graph file + search comparison table |
| **P3** | **Riddhi** | Predictor (A, A+, A++, then B) | 3 | backtest table, B vs A+ test |

P1 produces the two files that P2 and P3 consume. To avoid waiting, **P1 pushes a small stub of both files
within the first hour** (real column names, ~200 rows of fake values, clearly named `*_STUB.csv`). P2 and P3
code against the stub, then switch to the real files when P1 pushes them (target: end of day 2).

## Setup (everyone, once)
1. `git pull origin main`, then `python3 -m venv .venv && source .venv/bin/activate`.
2. `pip install pandas numpy scikit-learn PyYAML jsonschema pytest` (skip torch and anthropic: not needed here).
3. The data is **not in git**. Parth shares these from Google Drive (zip, put them at the same paths):
   `data/interim/asrs_clean.csv` (112 MB), `data/processed/weather_region_month.csv`,
   `data/processed/bts_region_month.csv`, `data/processed/sparsity_series.csv`.
4. `python3 -m pytest -q` should say 65 passed.
5. Work on your own branch (`p1-labeller`, `p2-graph`, `p3-predictor`), open a pull request into `main`.
   Each person mostly adds new files, so merges should not conflict. Only P1 edits `configs/project.yaml`
   for labelling settings; others ask P1 or add a new section at the bottom.

Read first: `CLAUDE.md`, `docs/PHASE1_CHECKLIST.md`, the end of `docs/decisions.md` (D-10 to D-16),
`src/ahis/reader/baselines.py` (the TF-IDF code), `src/ahis/forecasting/target.py`.

---

## P1 - Labeller and trend tables (Phase 2, steps 1 and 4)

**Why it is tricky: do not label the training reports with a model trained on them.** In-sample predictions are
too clean, while 2024+ reports get honest predictions, so the predictor would see a fake change in the signal.
Use **cross-fitting**: split the training period (reports up to 2022-12) into 5 folds *by month blocks*, label each
fold with a model trained on the other four. Reports from 2023 onward are labelled by a model trained on all of
train (this is exactly what `run_baselines.py` does for dev and eval).

Steps
1. `scripts/label_corpus.py`: out-of-fold TF-IDF labelling of all ~51k reports (reuse `TfidfBaseline`; keep the
   probabilities, not only the 0/1 labels). Narrative only as input, never the synopsis (leaks the codes).
2. Write `data/processed/labels/labels_long.csv`, one row per (report, axis, label) with the probability:
   `acn, month, region, split, axis, label, prob, predicted(0/1)`. `region` = `ahis.data.airports.faa_region`,
   `split` = train / val / test. Skip rows with prob < 0.05 to keep the file small.
3. Write `data/processed/labels/region_month_shares.csv`: one row per (region, month), columns
   `region, month, n_reports` plus the **predicted share** of each contributing_factor and human_factor label
   (mean predicted probability over that region-month's reports), prefixed `cf_share_` / `hf_share_`.
   Add the same shares computed from the **human ASRS codes** (prefix `gold_cf_share_`, `gold_hf_share_`);
   P3 needs these for the A++ control.
4. Check the labelling: out-of-fold micro F1 on the train period should be close to the eval numbers in
   `docs/results/phase1_f1_table.md`. If it is much higher, something leaked.
5. A short trend table/plot (reports per region/category/month) for the demo.
6. Unit tests for the fold split (no month in both fit and predict parts) and the share calculation.

Done when: both files exist for all 51k reports, F1 check is written in `docs/results/`, tests pass, and
P2/P3 confirm they can read the files.

## P2 - Knowledge graph and A* (Phase 2, steps 2 and 3)

Input: `labels_long.csv` (use the stub first). Use **networkx** (`pip install networkx`; add it to `requirements.txt`).

Steps
1. **Nodes** = taxonomy labels: anomaly (15), contributing_factor (17), human_factor (12), plus the 5 hazard
   categories. About 50 to 100 nodes, so the graph can be shown on a slide. Primary_problem can be an
   edge attribute or extra nodes; decide and record it in `decisions.md`.
2. **Edges** between labels that occur on the same report. Edge **confidence = predicted probability**:
   for a pair (X, Y), use the mean over reports of `min(prob_X, prob_Y)`, and keep the **count of supporting
   reports (ACNs)**. Drop edges with fewer than N supporting reports (choose N, justify it).
3. **Edge cost** for search: `-log(confidence)` or `-log(P(Y | X))`, so a path of strong links is cheap.
4. **Search**: implement BFS, Dijkstra and A* yourself (not only the networkx calls) on queries such as
   "Fatigue -> Deviation - Altitude". Hand in a heuristic that is **admissible** (explain why, e.g. based on the
   cheapest possible edge or landmark distances) and test it: A* must return the same cost as Dijkstra.
5. **Compare** on ~50 query pairs: path cost, path length, nodes expanded, runtime. Table in `docs/results/`.
6. For each path, return the supporting ACNs so the Phase 5 assistant can cite them.
7. Wording rule: a path shows **association, not proven causation**. Do not say "causal".
8. Tests: tiny hand-made graph where the right answer is known; A* == Dijkstra on random graphs.

Done when: `src/ahis/graph/` (build + search), `scripts/build_graph.py`, comparison table, tests passing.

## P3 - Predictor (Phase 3)

Series: FAA region x the 5 categories in `configs/project.yaml` (`forecasting.categories`), only the viable
series listed in `data/processed/sparsity_series.csv` (the go/no-go verdict is in `data/processed/sparsity_report.md`).
Target: `ahis.forecasting.target.elevated_flags` (window 12, k_sd 1.0, D-4). Do not change it.

Steps
1. `src/ahis/forecasting/features.py`: one row per (region, category, month t). Lag rules (D-8):
   - weather and traffic: only data up to month **t-1**;
   - anything built from ASRS: only up to month **t-1-6** (filing lag = 6 months);
   - seasonality: month-of-year (sin/cos).
   Write a test that fails if any feature for month t uses data from t or later.
2. Models, all on the same rows, same folds:
   - **A**: weather + traffic + seasonality;
   - **A+**: A plus lagged raw ASRS report counts (the control);
   - **A++**: A+ plus lagged **human-coded** factor shares (`gold_cf_share_`, `gold_hf_share_` from P1);
   - **B**: A+ plus lagged **text-classifier** shares (`cf_share_`, `hf_share_` from P1).
   Start with logistic regression (with scaling) and one tree model (e.g. `HistGradientBoostingClassifier`).
3. **Backtest**: rolling-origin with an embargo, using `ahis.eval.splits.rolling_origin`. No random splits.
   Metrics: PR-AUC (positives are rare), ROC-AUC, Brier score; always print the base rate beside them.
4. **The test that matters: B vs A+** (and B vs A++): paired bootstrap over test months/series, 95% CI and p-value
   (`ahis.eval.metrics.paired_bootstrap_diff`). B vs A alone proves nothing.
5. Sensitivity: repeat with `k_sd` = 1.5, and with a different tree/linear model. Report which conclusions change.
6. Report the result **whichever way it goes**. "B does not beat A+" is a valid, publishable finding.
7. While waiting for P1's real files, build and test A, A+ and A++ (A++ uses the *gold* shares, which can be computed
   straight from `asrs_clean.csv`); plug B in last.

Done when: `scripts/run_forecast.py`, results table + sensitivity table in `docs/results/`, leakage tests passing,
and a one-paragraph honest conclusion in `docs/decisions.md`.

---

## Timeline (about 2 weeks, behind the original schedule, code freeze is Dec 10)
- Day 1: setup; P1 pushes the stub files; P2 and P3 start on the stub.
- Day 2: P1 pushes real `labels_long.csv` and `region_month_shares.csv`.
- Days 3 to 6: P2 builds graph + searches; P3 finishes features, A/A+/A++ and the backtest.
- Days 7 to 9: P3 plugs in B; P2 runs the comparison; P1 helps with tests, trend plots and review.
- Day 10: all results written up in `docs/results/`, checklists ticked, pull requests merged into `main`.

Check in daily with a short message: what is done, what is blocked, what you need from whom.
