# Feature audit: the 15 features of `Main_Features_Aviation_Hazard_Intelligence_System.pdf` against what is built

Audited 2026-11-17 against `origin/main` (commit `ed5d630`) on one Mac. Status words: **Done** (built, tested, results written),
**Done, with limits** (built, but a known weakness changes how far a claim goes), **Partial** (part of the feature as the feature list
describes it is missing), **Missing**.

## How the audit was done
- Full test suite: 683 passed, 21 skipped, 1 failed. The 21 skips need gitignored artifacts that are not on this Mac (the Phase 5 embeddings,
  `predictions.csv`, `labels_long.csv`); the 1 failure checks that the local graph file has 762 edges while this Mac's copy has 765 (a local
  data difference, documented in D-28 and D-36), not a code fault.
- Re-run on this Mac: the corpus labelling (matches the Phase 2 check to within rounding), the Phase 3 logistic-regression backtest (matches
  `phase3_backtest.md` exactly), the Phase 4 ablation and robustness audit, the fair DistilBERT run (Colab), A* vs Dijkstra on a rebuilt graph.
- **Not re-run:** the Phase 5 assistant evaluation (27 of 30). It needs the retrieval embeddings and a model download that are not on this
  Mac. What was checked instead: the pre-registration (50 questions committed before any assistant code, 30 test questions frozen by hash,
  scored once) in `docs/results/phase5_assistant.md` and the decision log. Treat the 27 of 30 as the team's result, not independently reproduced.

## The 15 features

| # | Feature | Status | Evidence | What is missing or weak |
|---|---|---|---|---|
| 1 | Aviation report analysis | **Done** | `src/ahis/asrs/loader.py`, 51,322 reports cleaned, loader tests | none |
| 2 | Hazard / causal factor extraction (Transformer / LLM) | **Done, with limits** | LLM on 200 dev reports (3 prompt styles); DistilBERT fair run; TF-IDF; `docs/results/phase1_f1_table.md`. TF-IDF is best (eval micro F1 0.760 / 0.685 / 0.692 / 0.530) | The LLM was not run on the eval set or at scale (D-15); the signal used downstream is TF-IDF, not an LLM |
| 3 | AI verification of extracted factors | **Done, with limits** | The LLM verification pass was run on the 200 dev reports (grounding 0.97, changed F1 by 0.01 or less, D-14). `src/ahis/assistant/verify.py` checks every citation the assistant shows against the analysts' codes | **Closed 2026-11-17 (D-41):** every predicted label now gets an evidence sentence and a support score (`reader/evidence.py`, `phase4_evidence.md`): deletion test 0.088 vs 0.015 for a random sentence, support ROC-AUC 0.706, filtering changes F1 by at most 0.002. No human has read the quotes (hand-check sheet `phase4_evidence_examples.md`); it is not retrieval against outside reference text |
| 4 | Knowledge graph of hazards | **Done, with limits** | `src/ahis/graph/`, 49 nodes, 765 edges (762 in the assistant's file), lift filter (D-28), supporting ACNs on every edge | Dense (about a third of all possible edges); nodes are the 49 taxonomy labels, not free-text concepts like "Low Visibility" |
| 5 | A* causal-chain search | **Done** | `src/ahis/graph/search.py`, BFS / Dijkstra / A* hand-written; A* equals Dijkstra on all 50 queries and on random graphs; landmarks expand 6.4 vs 25.2 nodes. Example: Weather -> Ground Event / Encounter -> runway_ground_safety | Paths show association, not causation (stated everywhere) |
| 6 | Hazard trend analysis | **Done, basic** | `docs/results/phase2_trends.md` and figures: reports per category per year, per region and category, classifier factor shares per region-month | No rolling-window risk signal and no statistical test of increasing vs decreasing |
| 7 | Weather + traffic data fusion | **Done, with limits** | `features.py` joins weather, BTS traffic, seasonality and ASRS signals with lags (D-8), leakage tests | Weather is one airport per region (loader's own note says it should be a multi-station average); the Phase 3 model A inherits this |
| 8 | Future hazard risk prediction (A, A+, A++, B) | **Done, with limits** | Phase 3 backtest, paired bootstrap, sensitivity runs, nowcast and long window (D-39). B does not beat A+ in any variant | Forecasts are close to the base rate; the test has little power (109 positives, thresholds loosened in Phase 0). Monthly, not weekly |
| 9 | Autoencoder anomaly detection | **Done** | `src/ahis/forecasting/anomaly.py`, expanding-window fit, lagged, ablation in `phase4_autoencoder.md`: no detectable gain | sklearn MLP autoencoder, not a deep-learning-framework model |
| 10 | Investigation priority system (CSP) | **Done, with limits** | `src/ahis/planner/`, greedy / backtracking / forward-checking solvers agree on all 29 months, 146 planner tests | Constraints are illustrative; no analyst time, urgency or staff expertise model (only item, region and category limits). No ground truth |
| 11 | RAG-based AI safety assistant (LLM, LangChain) | **Partial** | `src/ahis/assistant/`: local embeddings (MiniLM), retrieval, rule-based router, templated answers, refusal rule; 27 of 30 test questions correct | **No LLM and no LangChain: decided to skip, D-42** (zero-expense rule D-15). The Ollama app was removed from this Mac (broken `/usr/local/bin/ollama` link), but the llama3 8B model files (4.66 GB) remain in `~/.ollama`; nothing is running. An 8B model is heavy for 8 GB of RAM. The answer is a template, not a generated answer from an LLM |
| 12 | Evidence / citation system | **Done** | ACN and graph-path citations on every answer; citation checker; report citations 100% supported by construction, graph-edge citations 72% | The graph-edge figure mixes assistant error with classifier noise |
| 13 | Expert-system baseline | **Done** | Keyword rules (`reader/baselines.py`) are a rule-based baseline for **extraction** (micro F1 0.495 / 0.359 / 0.284 / 0.284) | **Closed 2026-11-17 (D-41):** 12 hand-written IF-THEN rules (3 per category), hashed before any result, scored in the same backtest (`forecasting/expert.py`, `phase4_expert_baseline.md`): PR-AUC 0.244, Brier 0.190, the same as the no-model base rate and not detectably different from Model A. No visibility column exists, so "IF visibility is low" could not be written |
| 14 | Prompt engineering experiment | **Done, with limits** | Zero-shot, few-shot, structured prompts and verification, 600 runs on 200 dev reports, paired tests, `phase1_dev_f1_table.md` | Dev set only; the prompt-v2 idea was never tested fairly (removed from tables, D-27) |
| 15 | Robustness / bias testing | **Done, with limits** | Robustness audit (`phase4_robustness.md`): flip rates 12 / 15 / 4 / 25% under combined edits | **Bias check closed 2026-11-17 (D-41, `phase4_subgroups.md`):** primary_problem is much worse on reports with an identified airport (0.508 vs 0.700) and human_factor on the shortest narratives (0.416 vs 0.534). Measures agreement with the analysts only; TF-IDF reader only; cause of the primary_problem gap not investigated |

## Also in the feature list's note
- "A small explicit Transformer implementation is recommended": **not built.** DistilBERT was fine-tuned from pretrained weights; no Transformer
  was implemented from scratch.
- Responsible AI evaluation covers hallucination (citation checker, LLM grounding), robustness and, once added, bias.

## Summary (updated 2026-11-17 after D-41)
- **Done or done with limits: 14 of 15.** Partial: 1 (feature 11, the RAG assistant has no LLM and no LangChain). Not built: the recommended from-scratch Transformer.
- The three gaps closed on 2026-11-17 (features 3, 13, 15) are in D-41; two of them (expert rules, evidence filter) are honest negative results, and the bias check found two real gaps.
- The core of the project (reader, graph + A*, forecast experiment, autoencoder, planner, assistant, citations) is built and honestly reported.
  The gaps are the expert-system baseline, the bias check, evidence quotes for the labels, the LLM + LangChain layer in the assistant, and an
  explicit Transformer.

## Gaps still open
1. ~~Expert-system risk baseline~~, ~~bias / subgroup check~~ and ~~evidence quotes~~: **done, D-41.**
4. **Explicit small Transformer** (recommended note): a from-scratch encoder trained on the narratives, scored with the same harness.
5. **LLM + LangChain layer for the assistant** (feature 11): decided to skip, D-42. Stays partial.
