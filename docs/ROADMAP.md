# Roadmap (v2)

Week numbers are relative to the team's start date, not calendar dates. Confirm dates and owners in `docs/decisions.md` D-1.
Assumes part-time work alongside other coursework.

## Phase 0 - Foundations and go/no-go (Week 1)
- Repo, data downloads, loader tested on a real export, taxonomy frozen from real value counts.
- **Sparsity go/no-go:** are there enough airport-category series with enough elevated months to test B vs A+?
- Pick the LLM, price it, run a 200-report pilot.
- Freeze extraction schema v1.0 and taxonomy v1 (target Oct 14).
- Literature review draft (`docs/literature_review_draft.md`), incl. the two unverified papers.
- Deliverable: `PHASE0_CHECKLIST.md` fully ticked, verdict recorded.

## Phase 1 - Reader: extraction and verification (Weeks 2-3)
- Ingestion at full scale, LLM extraction, verification pass.
- Baselines: rule-based, TF-IDF classifier.
- Prompt experiment: zero-shot vs few-shot vs structured output on the fixed 500-report eval set.
- Evaluate vs ASRS gold labels with bootstrap CIs.
- Deliverable: a measured F1 table. This is a complete gradeable project on its own.

## Phase 2 - Knowledge graph and Transformer (Weeks 4-5)
- Graph from verified factors (50-150 nodes), A* vs Dijkstra vs BFS on path quality and nodes expanded.
- Trend aggregation by airport / region / time.
- Small fine-tuned Transformer for one label-classification task.

## Phase 3 - Predictor (Weeks 6-7)
- Build weather + traffic + seasonality features with the lags from D-8.
- Model A, A+, B. Rolling-origin backtest with embargo. Paired bootstrap on B - A+.
- Report the result whichever way it goes, and the sensitivity to the elevated-month threshold (1 SD vs 1.5 SD).

## Phase 4 - Supporting modules (Week 8)
- Autoencoder anomaly score as a feature (re-run A/A+/B with it as an ablation).
- Robustness audit with flip rates.

## Phase 5 - Assistant (Week 9)
- RAG assistant with ACN and graph-path citations; refuses when evidence is missing.
- Evaluate citations: does each cited report actually support the claim?

## Phase 6 - Stretch (Week 10)
- CSP investigation planner, only if Phases 1-5 are solid.

## Phase 7 - Integration and pre-submission (Weeks 11-12)
- One end-to-end demo flow, methodology and results write-up, honest failure cases, code and docs pushed.

## Phase 8 - Final polish (last two weeks)
- Rehearse the demo and Q&A, check every reported number has a source, label unbuilt items as future work.

## Cut order
CSP planner, then simplified autoencoder, then a smaller robustness audit. Never cut the gold-label evaluation or B vs A+.
