# Roadmap (v3, zero-expense)

Week numbers are relative to the team's start date, not calendar dates. Confirm dates and owners in `docs/decisions.md` D-1.
Assumes part-time work alongside other coursework.

## Zero-expense rule (D-15, 2026-10-21)
- The project spends **no money, no API credits and no Claude/ChatGPT subscription usage**. Every step below runs on
  free public data, the team's own laptops, or free tools (scikit-learn, PyTorch, Hugging Face models, Ollama, Google Colab's free tier).
- The LLM experiment is **finished** (Phase 1, 600 runs on the 200-report dev set). It covers the course's LLM module.
  No further LLM runs are planned.
- Bulk labelling of reports (for the graph and the forecast) uses **free trained models**: TF-IDF + logistic regression,
  or the fine-tuned Transformer if it scores higher.
- Before any new step that could cost money or account usage, write it down in `docs/decisions.md` and get the team's OK first.

## Phase 0 - Foundations and go/no-go (Week 1) - DONE
- Repo, data downloads, loader tested on a real export, taxonomy frozen from real value counts.
- Sparsity go/no-go: GO at FAA-region x top-5-category granularity (D-2e).
- Extraction schema v1.0 and taxonomy v1 frozen.
- Deliverable: `PHASE0_CHECKLIST.md` fully ticked, verdict recorded.

## Phase 1 - Reader: who labels the reports best? (Weeks 2-3) - DONE (D-16)
- Locked dev (200) and eval (500) report sets. DONE
- Baselines: prevalence, keyword rules, TF-IDF classifier, scored on dev and eval. DONE
- LLM experiment: zero-shot vs few-shot vs structured prompts + verification on the dev set. DONE, closed (D-14, D-15)
- Fine-tuned small Transformer (DistilBERT) on the train split, run locally or on free Colab; scored with the same harness.
- Error analysis of ~50 mistakes; pick the best free reader for Phases 2-3.
- Deliverable: a measured F1 table (dev: all readers incl. LLM; eval: all non-LLM readers). Complete gradeable project on its own.

## Phase 2 - Knowledge graph and full-corpus labelling (Weeks 4-5) - DONE (D-17, D-18, D-28)
- Label every report with the best free reader (seconds to minutes, no usage).
- Graph from those labels (50-150 nodes); **edge confidence = the classifier's predicted probability**
  (replaces the LLM verification score in the original plan).
- A* vs Dijkstra vs BFS on path quality and nodes expanded.
- Trend aggregation by region / category / month.

## Phase 3 - Predictor (Weeks 6-7) - DONE (D-25)
- **Status (2026-11-03): done by P3 (Riddhi).** Result: B does not beat A+ or A++ in the main run or the sensitivity runs. See `docs/results/phase3_forecast.md` and D-19 to D-25.
- Build weather + traffic + seasonality features with the lags from D-8.
- Model A, A+, B, where **B adds the text-classifier signal** (factor shares per region-month).
- Add **A++ = A+ plus the shares of human-coded factors** as an extra control, so a B gain can't just be the
  information already in the analysts' codes.
- Rolling-origin backtest with embargo. Paired bootstrap on B - A+.
- Report the result whichever way it goes, and the sensitivity to the elevated-month threshold (1 SD vs 1.5 SD).

## Phase 4 - Supporting modules (Week 8) - DONE (D-26)
- Autoencoder anomaly score as a feature (re-run A/A+/B with it as an ablation). CPU is enough.
- Robustness audit on the **trained reader**: reword ~200 reports and swap irrelevant entities (rule-based or with a
  free local paraphrase model), then report the label flip rate.

## Phase 5 - Assistant (Week 9) - DONE (D-29 to D-34)
- **Status (2026-11-15): done by P1 (Manya, retrieval), P2 (Mehak, graph evidence, router, answers) and P3 (Riddhi, forecast evidence, citation checker, evaluation).** On the 30 test questions, scored once after every rule was frozen: 27 correct decisions (90%), 1 wrongly refused, 2 wrongly answered; every citation is checked against the analysts' codes (report citations are 100% supported by construction, graph edges 72%). See `docs/results/phase5_assistant.md`.
- Retrieval over the labelled reports with **free local embeddings** (e.g. a small sentence-transformers model on the laptop).
- Answers built from retrieved reports, labels and A* paths, with ACN and graph-path citations; refuses when evidence is missing.
- Language generation: templated answers by default; a small free local model via Ollama is
  optional. No paid or subscription calls.
- Evaluate citations: does each cited report actually support the claim?

## Phase 6 - Stretch (Week 10) - DONE (D-35)
- CSP investigation planner, only if Phases 1-5 are solid. Plain code, no cost.
- **Status (2026-11-15): done by Riddhi.** A hand-written constraint-optimisation planner over the 16 report series (limits and score illustrative, no ground truth). The exact searches agree in all 29 test months, greedy is optimal at the default limits and not when region or category limits bind, and the hindsight check gives no support for the order as a risk ranking. A method demonstration, not a validated tool. See `docs/results/phase6_planner.md`.

## Phase 7 - Integration and pre-submission (Weeks 11-12) - DONE except three open items (D-36)
- **Status (2026-11-15):** demo (`scripts/demo.py`, `docs/DEMO.md`, saved run), report (`docs/REPORT.md`) and number sources (`docs/NUMBERS.md`) done; tested on a fresh clone on one machine. **Open:** the submission date and hand-in format, a second person's review, a second machine.
- One end-to-end demo flow, methodology and results write-up, honest failure cases, code and docs pushed.
- The write-up states the zero-expense rule and why the LLM was evaluated but not used for bulk labelling
  (TF-IDF beat it on ASRS's own codes; D-14).

## Phase 8 - Final polish (last two weeks) - DONE except what needs the team (D-37)
- **Status (2026-11-15):** number audit by tests, `docs/FUTURE_WORK.md`, `docs/QA_PREP.md`, `docs/REHEARSAL_LOG.md`, final fresh-clone check. **Open:** second readers, mock Q&A, human rehearsals, the submission package.
- Rehearse the demo and Q&A, check every reported number has a source, label unbuilt items as future work.

## Cut order
CSP planner, then simplified autoencoder, then a smaller robustness audit, then the local-model option in the
assistant (keep templated answers). Never cut the gold-label evaluation or B vs A+.
