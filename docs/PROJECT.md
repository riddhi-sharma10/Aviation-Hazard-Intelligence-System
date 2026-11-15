# Aviation Hazard Intelligence System (AHIS) - project brief

Condensed brief so Claude Code and teammates share one description. The full v2 write-up is the team's Google Doc
(https://docs.google.com/document/d/1oWOOrvuFAD3hZd5oFa1XejTji8-Chsdv3rwJzMwTIR8/edit). If you export that doc as Markdown
and drop it here, it can replace this file.

> **Update 2026-10-21 (D-15, zero-expense rule):** the project spends no money, API credits or subscription
> usage. The LLM extraction below was run once as an experiment on 200 dev reports (it covers the course's
> LLM module); a free TF-IDF classifier beat it, so bulk labelling, the graph, Model B's signal and the
> assistant all use free trained or local models. Where this brief says "LLM", read "best free reader"
> for everything after Phase 1. Current plan: `docs/ROADMAP.md` (v3).

> **What was built (2026-11-15, D-36):** Layer 1 (reader: TF-IDF, with the LLM tested once on 200 dev reports; graph with BFS, Dijkstra and A*), Layer 2 (A, A+, A++ and B, a negative result), Layer 3 (a rule-based assistant that cites ACNs and graph paths, no LLM), the autoencoder feature, the robustness audit and the CSP planner (a method demonstration). **Not built or not finished:** the LLM at scale, the verification pass as a bulk step, the fair DistilBERT re-run, the human ceiling estimate. Read the sections below as the original plan; results are in `docs/REPORT.md`.

## Problem
Aviation safety reports (NASA ASRS) contain rich causal detail in free text, but current forecasting work uses only structured
data (weather, traffic, schedules). Question: **does the information an LLM extracts from report text help predict
which airport-months will see elevated hazard reporting, beyond what the raw report counts already tell us?**

## Data
- NASA ASRS reports 2018-2025 (narrative, synopsis, airport, month, and human-coded fields).
- NOAA weather and BTS/FAA traffic, aggregated to airport-month.

## Layer 1 - Reader
1. Ingest and clean ASRS exports (`src/ahis/asrs/loader.py`).
2. LLM extracts causal factors per report into the schema in `schemas/extraction_record.schema.json`. Each factor
   has an axis, a taxonomy label, a supporting evidence quote and a verification block.
3. A second verification pass scores each factor against the source text (a "supported" verdict needs evidence).
4. Evaluate extraction against ASRS human-coded labels (multi-label micro / macro / per-class F1 with bootstrap CIs).
   Compare zero-shot, few-shot and structured-output prompting on one fixed eval set (500 reports, seed 42), plus a
   rule-based baseline and a TF-IDF classifier.
5. Build a knowledge graph of 50-150 nodes with edge cost = -log(confidence) and search causal chains with A*,
   comparing to Dijkstra and BFS. This shows association in the reports, not proven causation.

## Layer 2 - Predictor (the core experiment)
Target: per (airport, hazard category, month), is the count "elevated" (see D-4 in `docs/decisions.md`)?
- **Model A**: weather + traffic + seasonality.
- **Model A+**: A plus lagged raw ASRS report counts. This is the control.
- **Model B**: A+ plus the LLM-extracted signal (factor frequencies, verification-weighted).
- Deciding comparison: **B vs A+**, with rolling-origin backtesting, an embargo for the reporting lag (D-8), paired bootstrap
  CIs, PR-AUC, F1 on the elevated class and Brier score. A null result is a valid, reportable outcome.
- Support: autoencoder anomaly score on weather/traffic as an extra feature; fine-tuned small Transformer as a baseline
  for label classification.

## Layer 3 - Assistant
RAG assistant over the extraction database and forecasts. Every answer cites report IDs (ACNs) and, where relevant, the A*
graph path. Answers with no supporting evidence say so.

## Responsible AI
Robustness audit: reword reports, swap irrelevant entities, check whether extracted labels flip. Report the flip rate.

## Stretch
CSP-based investigation-priority planner. Cut first if time is short.

## Honest novelty statement
Extraction of factors from ASRS text with LLMs, and aviation knowledge graphs, are established. We found no work
that (a) uses a classical search algorithm over an aviation causal graph to rank explanation paths, or (b) tests whether
LLM-extracted report signal improves forecasting once raw report counts are controlled for. "We found no..." is the
strongest wording we can justify. Closest prior art is listed in `docs/literature_review_draft.md`.

## Priorities if time runs short
Never cut: the gold-label extraction evaluation and the B vs A+ experiment. Cut in this order: CSP planner, simplify autoencoder,
shrink robustness audit.
