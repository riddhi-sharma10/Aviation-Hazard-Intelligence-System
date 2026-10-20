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

## Status: Phase 0 complete (2026-10-20)

| Phase | What it covers | Status |
|---|---|---|
| **0 - Foundations & go/no-go** | Data downloads, loader, taxonomy freeze, sparsity verdict, LLM pick | **Done** |
| 1 - Reader | Full-scale extraction, verification, baselines, F1 vs gold labels | Not started |
| 2 - Knowledge graph & Transformer | Graph + A*/Dijkstra/BFS, small fine-tuned Transformer | Not started |
| 3 - Predictor | Model A / A+ / B, rolling-origin backtest, B vs A+ | Not started |
| 4 - Supporting modules | Autoencoder feature, robustness audit | Not started |
| 5 - Assistant | RAG with citations | Not started |
| 6 - Stretch | CSP investigation planner | Not started |
| 7 - Integration | End-to-end demo + write-up | Not started |
| 8 - Final polish | Demo rehearsal, source-check every number | Not started |

Full phase detail: `docs/ROADMAP.md`. Phase 0 checklist with what's actually ticked:
`docs/PHASE0_CHECKLIST.md`.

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
- Someone runs the 200-report pilot (`scripts/run_extraction_pilot.py`) with their own free API key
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

# 200-report extraction pilot (needs GEMINI_API_KEY, free at aistudio.google.com/apikey -
# or ANTHROPIC_API_KEY with --provider anthropic for Claude Haiku 5.5, real but tiny cost)
export GEMINI_API_KEY=...
python scripts/run_extraction_pilot.py --n 200
```

## Repo layout
```
configs/            project.yaml (all tunable settings, nothing hardcoded) + taxonomy_v1.yaml (frozen)
schemas/             extraction_record.schema.json (frozen v1.0) + a worked example
src/ahis/            the actual package - asrs loading/taxonomy, data/airports, eval metrics,
                     forecasting (target + sparsity), schema validation, cost estimator
scripts/             one script per pipeline step - loaders, sparsity report, cost estimate,
                     extraction pilot, record validator, synthetic-data generator
tests/               unit tests (37, all on fake/synthetic data - fast, run them often)
data/                raw/ (gitignored downloads), interim/ (cleaned tables), processed/ (reports,
                     aggregated features) - all regenerable from the scripts above
docs/                PROJECT.md (the idea), ROADMAP.md (the plan), decisions.md (why everything
                     is the way it is), PHASE0_CHECKLIST.md (what's ticked), data_download_guide.md
```

## Novelty claim
We found no prior work that (a) uses a classical search algorithm over an aviation causal graph to
rank explanation paths, or (b) tests whether LLM-extracted report signal improves forecasting once
raw report counts are already controlled for. Closest prior art: `docs/literature_review_draft.md`.

## If time runs short
Never cut the gold-label extraction evaluation or the Model B vs A+ comparison - that's the actual
experiment this project is testing. Cut in this order: CSP planner, simplify the autoencoder,
shrink the robustness audit.
