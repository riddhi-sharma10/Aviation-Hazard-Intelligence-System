# Decision log

Status: **PROPOSED** = written by the kit, needs the team's yes. **DECIDED** = team agreed (add date and who).
Nothing below is DECIDED yet. Change the status and add a reason when you agree or override.

## D-1 Deadlines and owners
- Status: PROPOSED
- Freeze extraction schema and taxonomy by **Oct 14**. Sparsity go/no-go result before that.
- Owners are not assigned in this kit. See `claude/aviation-ai-team-division.md` in the Project and confirm.

## D-2 Gold-label fields from ASRS
- Status: PROPOSED
- Evaluate the LLM extractor against these coded fields: Events > Anomaly, Assessments > Contributing Factors /
  Situations, Assessments > Primary Problem, Person > Human Factors. `Result` is kept for later analysis.
- Reason: they are human-coded by ASRS analysts, so they are an independent yardstick. They are noisy, so F1 has a ceiling.

## D-3 Airports and date range
- Status: PROPOSED
- 2018-01 to 2025-12; top 50 airports by report count. Airports with unresolved codes (ZZZ) are excluded from forecasting.
- Reason: enough months for a 12-month trailing window plus train, validation and test. Check the sparsity report before locking.

## D-4 Forecast granularity and target
- Status: PROPOSED
- Monthly, per (airport, hazard category).
- Elevated iff count_t > mean(t-12..t-1) + 1 x SD(t-12..t-1). Undefined (NaN, excluded) if fewer than 12 months
  of history or trailing mean < 1.0.
- Reason: ASRS dates are month-level only. A trailing-window rule uses no future data.
- Risk: the 1 SD cutoff and the 12-month window are arbitrary. Try 1.5 SD as a sensitivity check, and report both.

## D-5 LLM provider, model and budget cap
- Status: PROPOSED (updated 2026-10-13, supersedes the 2026-09-24 note)
- Provider: Anthropic. Model: Claude Haiku 5.5 (`claude-haiku-5-5`), $0.10/$0.50 per Mtok in/out for
  prompts under 100K tokens (platform.claude.com/docs/en/about-claude/pricing, checked 2026-10-13;
  Haiku 4.5 at $1/$5 is still available but Haiku 5.5 is cheaper and current-generation). USD/INR set
  to 95.0 (checked 2026-10-13). `budget_cap_inr` set to a starting 2000 for the pilot + prompt
  experiment - raise after the real pilot bill, team should confirm the number.
- Reason: extraction is short-narrative structured JSON, a well-defined task; Haiku 5.5 is the
  cheapest current Claude model and the per-report prompts are far under the 100K-token tier
  boundary. Escalate to Sonnet 5 ($2/$10) if the 200-report pilot shows Haiku missing too many
  gold-label factors.
- Cost estimate with these prices, assuming ~20,000 reports (placeholder until the full pull):
  pilot (200 reports) ~Rs 10, prompt experiment (1,500 calls) ~Rs 71, full corpus (~44,000 calls)
  ~Rs 951. All comfortably under a few thousand rupees - budget is not the binding constraint here.
- Next step: team confirms or overrides, re-checks prices on the day of the real run (they change -
  checked twice already, 2026-09-24 and 2026-10-13, and the cheapest model changed both times), runs
  `scripts/estimate_cost.py` with the real report count once the full pull is done, then a 200-report
  pilot and compares the real bill to the estimate before any full run.

## D-6 Knowledge graph node granularity
- Status: PROPOSED
- 50 to 150 nodes (taxonomy labels plus a few merged concepts), edge cost = -log(confidence).
- Reason: small enough to inspect by hand, large enough that A* vs Dijkstra vs BFS is a meaningful comparison.

## D-7 Prior-art reads still to do
- Status: PARTIALLY DONE (updated 2026-10-13)
- Done: arXiv 2608.04697 (HaGen) read in full - confirmed scenario generation, not a predictor, safe to cite.
- Still open: the Ren/Zhang/Jia RAG-causal-identification paper (SSRN + ScienceDirect both blocked
  automated fetch twice - someone needs to open it manually, e.g. via a university library proxy),
  RACI paper, the "96.2% incident + weather" paper, SafeAeroBERT, and the ASO link. Read each and
  note in `docs/literature_review_draft.md` what it does and does not do before any novelty sentence
  is finalized.

## D-8 Information lag
- Status: PROPOSED
- ASRS reports keep arriving after the incident month, and same-month weather is not known at forecast time.
- Weather and traffic features use data through t-1. ASRS features use data through t-1 minus the filing lag
  (`asrs_filing_lag_months`, default 1). The backtest uses an embargo window.
- Action: measure the real filing lag from the data (report date vs when counts stabilise) and update the config.

## D-2b Pilot pull findings (Jan-Feb 2018, 944 ACNs, 2026-09-24)
- Status: INFORMATIONAL - not a decision, but should shape D-3 and taxonomy freezing.
- **Export cap is 5,000, not 10,000.** The live dbol.html tool refused a Jan-2017 to Jan-2025 pull
  (42,763 ACNs) with a hard dialog at 5,000. Fixed `EXPORT_CAP` in `src/ahis/asrs/loader.py` and
  `docs/data_download_guide.md`. Full range averages ~5,300 ACNs/year, so slice by half-year, not
  by year, when downloading 2018-2025.
- **ZZZ (unidentified airport) is common**: 55.7% of "Airport"-locale reports (378/678) are ZZZ,
  confirming the loader's assumption. This directly cuts into forecasting sample size (D-3) -
  worth re-checking sparsity on the real full pull before assuming top-50-airports is viable.
- **Taxonomy gaps found**: several frequent real anomaly values have no candidate hazard_category
  in `configs/taxonomy_v1.yaml` yet - "Inflight Event / Encounter CFTT / CFIT" (81 of 944, ~8.6%,
  a serious safety category), "Flight Deck / Cabin / Aircraft Event Smoke / Fire / Fumes / Odor"
  (37), "Inflight Event / Encounter Fuel Issue" (35), "Inflight Event / Encounter Wake Vortex
  Encounter" (10). CFIT in particular is large enough that it should probably become its own
  hazard category rather than being left uncategorized.
- Full value counts: `data/interim/asrs_clean_value_counts.md` (regenerate after the full pull).
- Action: after the full 2018-2025 pull, revisit `taxonomy_v1.yaml` hazard_categories with real
  volumes across the whole range, not just this 2-month sample, before freezing.

## D-9 Airport-code mapping across sources
- Status: OPEN
- ASRS uses FAA-style 3-letter codes (ORD). NOAA stations and BTS use different keys. `src/ahis/data/airports.py`
  has a first-guess ICAO mapper (K + code, with overrides for AK/HI/PR). Manya to build and check the real crosswalk.
