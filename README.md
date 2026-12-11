# Aviation Hazard Intelligence System (AHIS)

End-term AI project (BMU B.Tech CSE), team of four: Parth, Manya, Mehak, Riddhi.

A free trained reader labels NASA ASRS incident narratives with causal factors (an LLM was tested once on 200 reports and a
TF-IDF classifier beat it, D-14, D-15), a knowledge graph of label co-occurrence is searched with A*, and a forecaster tests
whether the text signal helps predict elevated hazard reporting beyond what raw report counts, weather and traffic already tell us.
**It did not (a negative result, D-25).** A rule-based assistant answers questions with citations to report IDs and graph paths.
No money and no LLM calls were used after the one experiment (D-15). Full write-up: `docs/REPORT.md`.

Start with `CLAUDE.md` (rules and repo layout), `docs/PROJECT.md` (the full idea), and
`docs/ROADMAP.md` (the 8-phase plan). `docs/decisions.md` is the running decision log - every
non-obvious choice (why this model, why this threshold, why this date range) is written down
there with a reason, not just a value.

## What is in the project

| Layer | What it does | Where |
|---|---|---|
| Reader | Labels each ASRS narrative with anomaly, contributing-factor, primary-problem and human-factor labels (TF-IDF + logistic regression; narrative only, never the synopsis or the ACN) | `src/ahis/reader/`, D-16 |
| Knowledge graph | 49 label nodes, edges from co-occurrence, searched with hand-written BFS, Dijkstra and A* (association, not causation) | `src/ahis/graph/`, D-18, D-28 |
| Predictor | Models A, A+, A++ and B on 16 FAA-region x hazard-category series, rolling-origin backtest with an embargo, paired bootstrap | `src/ahis/forecasting/`, D-19 to D-25 |
| Assistant | Local embeddings, a rule-based router, fixed templates, citations to ACNs and graph paths, refusals, a citation checker | `src/ahis/assistant/`, D-29 to D-34 |
| Supporting modules | Autoencoder anomaly feature, robustness audit, expert-rule baseline, subgroup bias check, evidence quotes, a from-scratch Transformer | D-26, D-41, D-43 |
| Planner (stretch) | Constraint-optimisation investigation planner, a method demonstration | `src/ahis/planner/`, D-35 |
| Workbench and dashboard | Local interfaces over the same artifacts | `docs/WORKBENCH.md`, `docs/DASHBOARD.md` |

```
NASA ASRS reports + NOAA weather + BTS traffic
        -> loader and taxonomy (frozen) -> reader labels (out-of-fold)
        -> graph (A*)  /  forecast features (A, A+, A++, B)  /  retrieval index
        -> assistant, forecaster, planner, workbench, dashboard
```

## Main results, stated plainly

- **The central experiment is a negative result.** Adding the text-classifier signal (Model B) to lagged raw report counts (A+) gave no detectable
  gain in Brier score, and no detectable gain over human-coded shares (A++), in the main run or any sensitivity run (D-23 to D-25, D-39). Every model is
  only slightly above the 0.239 base rate. The test could only see large effects (109 positives), so this is "no detectable gain", not proof of no signal.
- **A free TF-IDF reader beat the LLM we tested** on the 200 dev reports, and no Transformer (DistilBERT, or one written from scratch) beat TF-IDF on the eval set (D-14, D-38, D-43).
- **The assistant** answered 27 of 30 frozen test questions correctly (17 of 18 answerable answered, 10 of 12 unanswerable refused); citations are checked against the analysts' codes, not the narratives (D-31).
- **The planner** has no ground truth and gives no support as a risk ranking (D-35).
- Failures are listed, not hidden: `docs/results/phase5_assistant.md`, `docs/KNOWN_LIMITATIONS.md`.

## Rules the project follows

- No future leakage: weather and traffic through t-1, ASRS features through t-7 (6-month filing lag), rolling-origin backtests, never random splits.
- Real data only in reported numbers; synthetic files (ACNs starting with 9) are for testing code.
- Zero expense after the one LLM experiment (D-15); few-shot examples come from the train split only; nothing is tuned on the 500-report eval set.
- Forecasts are shown only with their base rate and a caveat; series and regions are never ranked; a graph path is an association.

## Responsible use

AHIS is a research demonstration on past, voluntarily filed reports, which are biased by who files and when. Do not use it to rank airports or
regions, to forecast individual events, or to assign fault. Reader labels agree with the analysts' codes only partly (the codes are noisy too).

## Data and privacy

ASRS, NOAA and BTS data are public but are not redistributed here: `data/` is gitignored except `.gitkeep`. No API keys or raw downloads belong in git.

## Status (2026-11-15): Phases 0 to 7 done, three Phase 7 items open (D-36)

| Phase | What it covers | Status |
|---|---|---|
| **0 - Foundations & go/no-go** | Data downloads, loader, taxonomy freeze, sparsity verdict | **Done** |
| 1 - Reader | Baselines, LLM experiment, F1 vs gold labels; best free reader is TF-IDF (D-16) | **Done** (fair DistilBERT re-run done, TF-IDF stays, D-38) |
| 2 - Knowledge graph | Label co-occurrence graph, hand-written BFS / Dijkstra / A* | **Done** (D-18, D-28) |
| 3 - Predictor | Model A / A+ / A++ / B, rolling-origin backtest, B vs A+ | **Done**: B does not beat A+ (negative result, D-25) |
| 4 - Supporting modules | Autoencoder feature, robustness audit | **Done**: no detectable gain (D-26) |
| 5 - Assistant | Retrieval, templated answers, graph and forecast evidence, citation check | **Done**: 27 of 30 test decisions correct (D-29 to D-34) |
| 6 - Stretch | CSP investigation planner | **Done**: a method demonstration with illustrative limits, no ground truth (D-35) |
| 7 - Integration | End-to-end demo + write-up | **Done** (`docs/REPORT.md`, `docs/DEMO.md`, `scripts/demo.py`); open: submission date and hand-in format, a second reader, a second machine (D-36) |
| 8 - Final polish | Number audit, future work, Q&A prep, rehearsal, final check | **Done** except what needs the team: second-reader checks, mock Q&A, timed rehearsals, the submission (D-37) |

Start here: `docs/REPORT.md` (the write-up), `docs/DEMO.md` (the demo), `docs/NUMBERS.md` (where each number comes from), `docs/KNOWN_LIMITATIONS.md`.

Full phase detail: `docs/ROADMAP.md`. Checklists with what's actually ticked:
`docs/PHASE0_CHECKLIST.md`, `docs/PHASE1_CHECKLIST.md`. Results: `docs/results/phase1_f1_table.md`, `phase3_forecast.md`, `phase4_summary.md`, `phase5_assistant.md`, `phase6_planner.md`.

**What Phase 0 delivered, concretely (as of 2026-10-20; the later phases are in the table above):**
- 51,322 clean ASRS reports loaded (2017-2026), taxonomy v1 **frozen** against real value counts
- NOAA weather and BTS flight-traffic data pulled and aggregated to FAA-region-month, **full
  2018-01..2026-05 range covered, no gaps**
- Sparsity go/no-go verdict: **GO**, at FAA-region x top-5-hazard-category granularity (not
  per-airport - the real data doesn't support that granularity; see D-2e in `docs/decisions.md`)
- Extraction record schema v1.0 **frozen**
- An LLM was priced for the pilot (D-5); the pilot was run once on 200 dev reports and then stopped for good (D-15, no money or API credits)

**Still open (see `docs/FUTURE_WORK.md`):** the full per-airport crosswalk (region level is proven and is what the GO verdict uses), the human ceiling estimate, and the Phase 7 items in D-36.

## Setup
```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # about 6 minutes, torch is large
python -m pytest -q                                      # more than 600 tests: about 1 minute with no data (the data-dependent ones skip), about 3 minutes with the data
```
Tested on a fresh clone with a clean environment on Windows, Python 3.13 (D-36). Data files are not in git: see `docs/data_download_guide.md`.

## Run the demo (about 70 seconds with `--auto`, offline, no cost)
```
python scripts/demo.py --auto            # or without --auto to pause between steps
python scripts/ask.py "How is fatigue associated with workload?"
python scripts/plan_investigations.py --month 2026-05
```
The demo needs the cleaned data, the labels, the graph, the retrieval index, the pinned predictions and the cached embedding weights; if one is missing it
says which one and how to build it. Script and fallback: `docs/DEMO.md`, saved run: `docs/demo/transcript.txt`.

## Workbench: the system a client uses (local, offline, no cost)

Analyse a report, ask the assistant, watch the monitor, set planner limits, upload your own reports, keep and export your work. Spec and limits: `docs/WORKBENCH.md`.

```
python scripts/build_workbench.py     # once per machine
python scripts/run_workbench.py       # opens http://localhost:8765
```

## Dashboard (local, offline, no cost)

```
streamlit run app/Home.py
```

Nine pages: Home, Reports and Reader, Trends, Knowledge Graph, Forecast, Assistant, Evaluation and Robustness, Planner, Features and Limits. It reads the same
files as the demo (see `docs/DEMO.md`, "Before you start") plus the saved tables in `docs/results/`, so a number on a page comes from a file and
is never typed in. A missing file gives a message naming the command that builds it. The Assistant page takes about two minutes to load the first
time (the retrieval index and the analysts' codes); the other pages load in seconds. Nine pages, specified in `docs/DASHBOARD_FINAL_SPEC.md` (colour theme: `docs/DASHBOARD.md`). For the expert-rule line on the Forecast chart run `python scripts/make_expert_predictions.py` once.

## Try the pipeline on fake data (tests the code only)
```
python scripts/make_synthetic_asrs.py
python scripts/load_asrs.py --raw-dir data/raw/synthetic --out data/interim/synthetic_clean.csv
python scripts/sparsity_report.py --clean data/interim/synthetic_clean.csv --tag synthetic
```
Numbers from synthetic data mean nothing. Do not report them.

## Real data pipeline
Raw downloads and processed outputs are gitignored (large, regenerable, and - for ASRS - not ours
to redistribute). Each loader is resumable, so a run that gets interrupted or hits a time limit
can just be re-run.
```
# ASRS (see docs/data_download_guide.md for the manual download steps first)
python scripts/load_asrs.py --raw-dir data/raw/asrs --out data/interim/asrs_clean.csv

# NOAA weather
python scripts/load_weather.py

# BTS flight traffic (download months manually from transtats.bts.gov first - see D-9 in decisions.md)
python scripts/load_bts.py --raw-dir data/raw/bts --out data/processed/bts_region_month.csv

# Sparsity / feasibility check
python scripts/sparsity_report.py

# Cost estimate before running the LLM on anything
python scripts/estimate_cost.py

```

## Phase 1 - Reader (extraction vs ASRS gold labels)
```
# Lock the 200-report dev set (2023) and 500-report eval set (2024-01..2026-05). Already done -
# the ACN lists are committed in configs/eval_sets/. Only re-run with a decisions.md entry.
python scripts/make_eval_sets.py

# Non-LLM baselines (prevalence, keyword rules, TF-IDF + logistic regression), ~3 min
python scripts/run_baselines.py

# LLM experiment - FINISHED, do not re-run (D-15: no more Claude usage or API credits). Kept only
# so the experiment is reproducible. Results: docs/results/phase1_dev_f1_table.md.
# Original notes: no money is spent (D-5c): this uses your own
# Claude Pro login through Claude Code's headless mode, 25 reports per call, 5 calls in parallel.
# Needs the `claude` CLI installed and logged in. If the Pro usage limit is hit, the run stops
# cleanly; re-run the same command later and it resumes.
python scripts/run_extraction.py --set dev --variant structured --provider claude_code
python scripts/run_extraction.py --set dev --variant zero_shot --provider claude_code   # and few_shot

# Once prompts are frozen, run the chosen variants on EVAL, with the threshold picked on dev
python scripts/run_extraction.py --set eval --variant structured --provider claude_code --prompts-frozen --verify-threshold 0.7

# Free alternative with no subscription: Gemini Flash Lite (500 requests/day) - slow but works
export GEMINI_API_KEY=...        # aistudio.google.com/apikey
python scripts/run_extraction.py --set dev --variant zero_shot --provider gemini

# F1 table with bootstrap CIs and paired comparisons, for every system scored on that set
python scripts/score_reader.py --set eval --compare <systemA> <systemB>
```

## Repo layout (summary; the full module list is in `CLAUDE.md`)
```
configs/            project.yaml (all tunable settings, nothing hardcoded) + taxonomy_v1.yaml (frozen)
                     + eval_sets/ (locked Phase 1 dev/eval ACN lists)
schemas/             extraction_record.schema.json (frozen v1.0) + a worked example
src/ahis/            the actual package - asrs loading/taxonomy, data/airports, eval metrics,
                     forecasting (target + sparsity), schema validation, cost estimator,
                     reader/ (Phase 1: locked splits, baselines, LLM extractor, scoring), graph/, forecasting/,
                     assistant/ (Phase 5), planner/ (Phase 6), demo/ (Phase 7)
scripts/             one script per pipeline step - loaders, sparsity report, cost estimate,
                     eval-set locking, baselines, LLM extraction, F1 scoring, record validator,
                     synthetic-data generator
tests/               unit and audit tests (more than 600; synthetic fixtures, plus checks of the write-ups against their result files)
data/                raw/ (gitignored downloads), interim/ (cleaned tables), processed/ (reports,
                     aggregated features) - all regenerable from the scripts above
docs/                PROJECT.md (the idea), ROADMAP.md (the plan), decisions.md (why everything
                     is the way it is), PHASE0/PHASE1_CHECKLIST.md (what's ticked), results/ (measured
                     tables), data_download_guide.md
```

## Documentation map

| Need | File |
|---|---|
| The write-up | `docs/REPORT.md`, with number sources in `docs/NUMBERS.md` |
| Every decision and its reason | `docs/decisions.md` |
| Limits and what is not claimed | `docs/KNOWN_LIMITATIONS.md`, `docs/FUTURE_WORK.md` |
| Demo and viva preparation | `docs/DEMO.md`, `docs/QA_PREP.md`, `docs/REHEARSAL_LOG.md` |
| Client system and dashboard | `docs/WORKBENCH.md`, `docs/DASHBOARD.md` |
| Feature coverage | `docs/FEATURE_AUDIT.md` |

## Team

Parth, Manya, Mehak and Riddhi (BMU B.Tech CSE). Each decision in `docs/decisions.md` names its owner.

## Novelty claim
We found no prior work that (a) uses a classical search algorithm over an aviation causal graph to
rank explanation paths, or (b) tests whether LLM-extracted report signal improves forecasting once
raw report counts are already controlled for. Closest prior art: `docs/literature_review_draft.md`.

## If time runs short
Never cut the gold-label extraction evaluation or the Model B vs A+ comparison - that's the actual
experiment this project is testing. Cut in this order: CSP planner, simplify the autoencoder,
shrink the robustness audit.
