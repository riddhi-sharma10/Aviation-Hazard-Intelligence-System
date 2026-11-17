# Aviation Hazard Intelligence System (AHIS)

End-term AI project, BMU B.Tech CSE. Team: Parth, Manya, Mehak, Riddhi.
Full idea: @docs/PROJECT.md. Roadmap: @docs/ROADMAP.md. Open decisions: @docs/decisions.md.

## What we are building (short)
Three layers on NASA ASRS (Aviation Safety Reporting System) incident reports:
(This is the original plan. After D-15 the reader is a free TF-IDF classifier and Model B uses text-classifier shares, not an LLM signal; the LLM was tested once on 200 dev reports. What was built and what was not is in `docs/REPORT.md` and `docs/FUTURE_WORK.md`.)
1. **Reader** - an LLM extracts causal factors from ASRS narratives, a verification pass scores each one,
   and the verified factors form a knowledge graph searched with A*.
2. **Predictor** - forecast whether an airport-month has *elevated* hazard reports for a hazard category.
   The experiment that decides the project:
   - Model A: weather + traffic + seasonality
   - Model A+: A plus lagged raw ASRS report counts (the control)
   - Model B: A+ plus the LLM-extracted signal
   - **B vs A+ is the comparison that matters.** B vs A alone proves nothing, because A+ already gets the
     information that ASRS counts carry.
3. **Assistant** - grounded RAG assistant that cites report IDs (ACNs) and A* graph paths.

Support pieces: autoencoder anomaly feature, fine-tuned Transformer baseline, robustness audit,
CSP planner (stretch goal only).

## Current phase
Phase 0 (go/no-go infrastructure) is DONE as of 2026-10-20 and was run on the full real data:
51,322 ASRS reports, NOAA weather and BTS traffic for 2018-01..2026-05, taxonomy v1 and schema v1.0
frozen, sparsity verdict GO at FAA-region x top-5-category granularity. See @docs/PHASE0_CHECKLIST.md.
Phase 1 (Reader) is DONE as of 2026-10-22 except one optional item (human ceiling estimate); best free reader = TF-IDF (D-16). See
@docs/PHASE1_CHECKLIST.md. Eval sets are locked in `configs/eval_sets/`; never tune on eval_acns.txt.
Phase 3 (Predictor) is DONE as of 2026-11-03: Model B (text-classifier shares) did not beat A+ (raw counts) or A++ (human-coded shares) in the main run or in the
sensitivity runs; all paired intervals include 0. A negative result, reported as one. See @docs/results/phase3_forecast.md and D-19 to D-25. Alaskan and Other are left out of
the comparison (D-19).
Phase 5 (Assistant) is DONE as of 2026-11-15: a rule-based, zero-cost assistant (local embeddings, fixed templates, no LLM) answering report, link and forecast questions with citations. On the 30 test questions, scored once after the rules were frozen, 27 decisions were correct (90%); 1 answerable question was wrongly refused and 2 unanswerable ones wrongly answered. Citations are checked against the analysts' codes: report citations are 100% supported by construction (human-codes-only label filter, D-33), graph edges 72%; a hand-check found the codes and a reading of the narrative differ on 30% of claims. See @docs/results/phase5_assistant.md and D-29 to D-34.
Phase 6 (stretch, CSP investigation planner) is DONE as of 2026-11-15 as a method demonstration: hand-written solvers over the 16 report series with illustrative limits and a rule-based score. There is no ground truth, so no accuracy is claimed, and the order of the plans gave no support as a risk ranking (hindsight check). See @docs/results/phase6_planner.md and D-35.
Phase 7 (integration) is DONE as of 2026-11-15 except three open items: end-to-end demo (`scripts/demo.py`, @docs/DEMO.md, saved run `docs/demo/transcript.txt`), the write-up @docs/REPORT.md with number sources @docs/NUMBERS.md (checked by `tests/test_phase7_numbers.py`), and a fresh-clone test on one machine. Open: the submission date and hand-in format (the freeze date is not set), a second person's review, and a second machine. See D-36.
Workbench (D-45, 2026-11-17): the client-facing system, built and tested, see `docs/WORKBENCH.md`.
Phase 8 (final polish) is DONE as of 2026-11-15 except what needs the team: number audit (tests recompute the headline numbers, `tests/test_headline_numbers.py`), @docs/FUTURE_WORK.md, @docs/QA_PREP.md, @docs/REHEARSAL_LOG.md and a final fresh-clone check. Open: second readers, mock Q&A, human rehearsals, the submission package. See D-37.

## Layout
- `src/ahis/` - library code (`asrs/` loader + taxonomy, `data/` airports, `forecasting/` target + sparsity,
  `eval/` metrics + splits, `reader/` Phase 1 extraction + baselines + scoring, `graph/` Phase 2 knowledge graph + search, `assistant/` Phase 5 retrieval, router, answers, forecast evidence, citation checker, evaluation, `planner/` Phase 6 candidates, score, solvers, `demo/` Phase 7 demo flow, `costs.py`, `schema.py`)
- `workbench/web/` + `src/ahis/workbench/` - the system a client uses (D-45, `docs/WORKBENCH.md`): `python scripts/build_workbench.py` once, then `python scripts/run_workbench.py`. It does not use the dashboard below.
- `app/` - Streamlit dashboard (`streamlit run app/Home.py`); `src/ahis/dashboard/` holds its tested logic, theme and charts (D-44, rebuilt from `docs/DASHBOARD_FINAL_SPEC.md`; colour theme in `docs/DASHBOARD.md`)
- `configs/project.yaml` - every tunable. Proposed values are tagged with decision IDs (D-x).
- `configs/taxonomy_v1.yaml` - FROZEN label sets (D-7b). `configs/eval_sets/` - locked Phase 1 ACN lists (D-10).
- `schemas/` - extraction record JSON Schema (v1.0, FROZEN)
- `scripts/` - CLIs: `load_asrs.py`, `load_weather.py`, `load_bts.py`, `sparsity_report.py`, `estimate_cost.py`,
  `make_eval_sets.py`, `run_baselines.py`, `run_extraction.py`, `run_transformer.py`, `error_sample.py`, `ceiling.py`, `run_autoencoder.py`, `run_robustness.py`, `run_expert.py`, `run_subgroups.py`, `run_evidence.py`, `score_reader.py`, `validate_records.py`,
  `make_synthetic_asrs.py`, `demo.py` (Phase 7), `make_expert_predictions.py` (dashboard), `build_workbench.py`, `run_workbench.py` (workbench)
- `data/` - gitignored except `.gitkeep`. Never commit raw ASRS/NOAA/BTS downloads or API keys.
- `tests/` - `python -m pytest -q` must pass before any commit

## Commands
```
pip install -r requirements.txt
python -m pytest -q
python scripts/load_asrs.py --raw-dir data/raw/asrs --out data/interim/asrs_clean.csv
python scripts/sparsity_report.py --clean data/interim/asrs_clean.csv
python scripts/estimate_cost.py --price-in <usd/Mtok> --price-out <usd/Mtok> --usd-inr <rate> --budget-cap-inr <n>
```

## Rules that must not be broken
- **No future leakage.** Anything used to predict month t must be known before t. Weather/traffic go through
  t-1; ASRS features go through t-1 minus the filing lag (D-8). Backtests are rolling-origin with an embargo,
  never random splits. There are tests for this; do not weaken them.
- **Targets use past data only** (D-4): elevated iff count_t > mean(t-12..t-1) + 1 SD of the same window.
- **Never report numbers from synthetic data.** Synthetic files and ACNs starting with 9 are for testing code.
- **Few-shot examples come from the train split only.** Gold labels for evaluation never enter prompts.
- **No more LLM usage or API credits (D-15).** Bulk labelling uses free trained models. Never plan paid or
  subscription-usage calls.
- **LLM input is the narrative only** - never the ASRS synopsis (analyst-written, leaks the codes) or the ACN.
- **Claude Haiku 5.5 rejects `temperature`** (non-default sampling params return 400) and may return thinking
  blocks first - read content blocks by type. Use the `anthropic` SDK, as `src/ahis/reader/llm.py` does.
- **Wording for novelty:** say "we found no...", never "nobody has...". Cite prior art honestly:
  Zhang & Mahadevan 2019 (text + structured fusion), AACKG (self-judgment verification),
  AI4AirSafe, arXiv 2604.13101 (aviation KGs with LLMs), arXiv 2608.04697 (HaGen, scenario generation).
- A* on the graph shows association, not proven causation. Do not claim causal discovery.
- Human ASRS codes are noisy, so F1 against gold labels has a ceiling below 1.0. Report micro, macro and
  per-class, with bootstrap CIs. Report negative results as plainly as positive ones.
- Do not hardcode LLM prices. They live in config or CLI flags (D-5).

## Unverified assumptions (check on a real export before trusting)
- The exact CSV header layout (two header rows vs flattened `Section__Field`). The loader handles both.
- `;` as the multi-value separator inside coded fields.
- `ZZZ` in Locale Reference means an unidentified airport.
- Taxonomy label lists are drafts; two labels were added because real records show them.
- The sparsity thresholds in `configs/project.yaml` are proposals.

## Working style
- Small, tested steps. Add a test with every new function in `src/`.
- When a decision is made, write it in `docs/decisions.md` with the reason and date.
- Prefer plain, honest reporting over impressive-sounding claims.
