# Aviation Hazard Intelligence System (AHIS)

End-term AI project (BMU B.Tech CSE), team of four: Parth, Manya, Mehak, Riddhi.

An LLM reads NASA ASRS incident narratives and extracts causal factors, a verified knowledge
graph explains causal chains with A* search, and a forecaster tests whether that LLM-extracted
signal helps predict elevated hazard reporting beyond what raw report counts + weather + traffic
already tell us. A grounded RAG assistant answers questions with citations.

Start with `CLAUDE.md` (rules and repo layout), `docs/PROJECT.md` (the full idea), and
`docs/ROADMAP.md` (the 8-phase plan). `docs/decisions.md` is the running decision log - every
non-obvious choice (why this model, why this threshold, why this date range) is written down
there with a reason, not just a value.

## Status (2026-11-15): Phases 0 to 6 done

| Phase | What it covers | Status |
|---|---|---|
| **0 - Foundations & go/no-go** | Data downloads, loader, taxonomy freeze, sparsity verdict | **Done** |
| 1 - Reader | Baselines, LLM experiment, F1 vs gold labels; best free reader is TF-IDF (D-16) | **Done** (fair DistilBERT re-run still pending, D-27) |
| 2 - Knowledge graph | Label co-occurrence graph, hand-written BFS / Dijkstra / A* | **Done** (D-18, D-28) |
| 3 - Predictor | Model A / A+ / A++ / B, rolling-origin backtest, B vs A+ | **Done**: B does not beat A+ (negative result, D-25) |
| 4 - Supporting modules | Autoencoder feature, robustness audit | **Done**: no detectable gain (D-26) |
| 5 - Assistant | Retrieval, templated answers, graph and forecast evidence, citation check | **Done**: 27 of 30 test decisions correct (D-29 to D-34) |
| 6 - Stretch | CSP investigation planner | **Done**: a method demonstration with illustrative limits, no ground truth (D-35) |
| 7 - Integration | End-to-end demo + write-up | Not started |
| 8 - Final polish | Demo rehearsal, source-check every number | Not started |

Full phase detail: `docs/ROADMAP.md`. Checklists with what's actually ticked:
`docs/PHASE0_CHECKLIST.md`, `docs/PHASE1_CHECKLIST.md`. Results: `docs/results/phase1_f1_table.md`, `phase3_forecast.md`, `phase4_summary.md`, `phase5_assistant.md`, `phase6_planner.md`.

**What Phase 0 delivered, concretely:**
- 51,322 clean ASRS reports loaded (2017-2026), taxonomy v1 **frozen** against real value counts
- NOAA weather and BTS flight-traffic data pulled and aggregated to FAA-region-month, **full
  2018-01..2026-05 range covered, no gaps**
- Sparsity go/no-go verdict: **GO**, at FAA-region x top-5-hazard-category granularity (not
  per-airport - the real data doesn't support that granularity; see D-2e in `docs/decisions.md`)
- Extraction record schema v1.0 **frozen**
- LLM picked and priced (Claude Haiku 5.5, see D-5) with a free-tier alternative (Gemini) wired up
  for the 200-report pilot run, since this is a college project with no budget to spend
- 37/37 tests passing

**Still open, not blocking Phase 1 planning:**
- Team needs to assign the 4 roles in `claude/aviation-ai-team-division.md` (NLP & Extraction;
  Knowledge & Classical AI; Prediction & Evaluation; Agent/Interface & Integration) to actual names
- Full per-airport crosswalk (region-level is already proven and is what Phase 0's GO verdict uses)

## Setup
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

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

## Repo layout
```
configs/            project.yaml (all tunable settings, nothing hardcoded) + taxonomy_v1.yaml (frozen)
                     + eval_sets/ (locked Phase 1 dev/eval ACN lists)
schemas/             extraction_record.schema.json (frozen v1.0) + a worked example
src/ahis/            the actual package - asrs loading/taxonomy, data/airports, eval metrics,
                     forecasting (target + sparsity), schema validation, cost estimator,
                     reader/ (Phase 1: locked splits, baselines, LLM extractor, scoring)
scripts/             one script per pipeline step - loaders, sparsity report, cost estimate,
                     eval-set locking, baselines, LLM extraction, F1 scoring, record validator,
                     synthetic-data generator
tests/               unit tests (62, all on fake/synthetic data - fast, run them often)
data/                raw/ (gitignored downloads), interim/ (cleaned tables), processed/ (reports,
                     aggregated features) - all regenerable from the scripts above
docs/                PROJECT.md (the idea), ROADMAP.md (the plan), decisions.md (why everything
                     is the way it is), PHASE0/PHASE1_CHECKLIST.md (what's ticked), results/ (measured
                     tables), data_download_guide.md
```

## Novelty claim
We found no prior work that (a) uses a classical search algorithm over an aviation causal graph to
rank explanation paths, or (b) tests whether LLM-extracted report signal improves forecasting once
raw report counts are already controlled for. Closest prior art: `docs/literature_review_draft.md`.

## If time runs short
Never cut the gold-label extraction evaluation or the Model B vs A+ comparison - that's the actual
experiment this project is testing. Cut in this order: CSP planner, simplify the autoencoder,
shrink the robustness audit.
