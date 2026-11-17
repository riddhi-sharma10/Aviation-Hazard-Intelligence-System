# The final dashboard: everything it should contain

Written 2026-11-17 for the team. This extends `docs/DASHBOARD.md` (the original plan and colour theme, built by Manya in D-40) with the results added since: the fair
DistilBERT run, the from-scratch Transformer, the expert-system baseline, the subgroup bias check, the evidence quotes, and the extended Phase 3 analyses.
Status words: **exists** (built, check it still says the right thing), **update** (built, but needs the newer results), **new** (not built yet).

## 0. The rules that hold on every page (do not break)
- Real NASA ASRS data only. No synthetic data, no ACNs starting with 9. No LLM and no paid service anywhere in the app (D-15, D-42).
- Every forecast shown next to its base rate. Alaskan and Other show a refusal (D-19), never a number. No "strongest" or "weakest" series (5 to 9 positives per series).
- Graph paths say "associated with", never "causes". A banner on the graph page says association only.
- A citation is "supported by the analysts' codes", never "shown in the report" (hand-check, `phase5_handcheck.md`).
- The B vs A+ negative result is on the Home page, in plain words, with "not proof the text carries no information".
- A missing artifact gives a message naming the file and the command that builds it. No tracebacks on screen.
- Forecast numbers come from the pinned predictions file, never a regenerated one (D-26). Gradient-boosting numbers carry the machine-dependence caveat.
- Every number on a page has a source line (the results file or decision it came from).

## 1. Global parts (every page)
| Part | Content | Status |
|---|---|---|
| Sidebar navigation | The 9 pages below, a dark/light toggle ("night ops" theme, B always visually distinct) | exists |
| Footer banner | "Real NASA ASRS data only. No LLM and no paid service is used anywhere in this app." | exists |
| **Data status panel** | A small panel listing which artifacts are present (`predictions.csv`, retrieval index, `labels_long.csv`, graph, `asrs_clean.csv`) and what each missing one blocks | **new** |
| Caveat chips | A short "read this" note on pages that need one (Forecast, Graph, Planner, Reader bias) | exists |
| Source captions | Under every chart and table: file and decision | exists, check each page |

## 2. The pages

### Page 1: Home (exists, update)
- The question in one sentence; the **headline result**: Model B does not beat A+ or A++, in the main run and every sensitivity run, a negative result reported as one.
- Status tiles: reports indexed, forecast test (109 elevated of 457, base rate 0.239), graph (49 labels, 765 or 762 edges), assistant (27 of 30 test decisions correct).
- The B vs A+ interval plot (0 = no difference; circle = interval contains 0).
- The three layers (Reader, Predictor, Assistant) with links; phase status list.
- **Add:** a "What we tried to rescue the forecast and what happened" line: fresh features (nowcast), a longer test window (D-39), the expert-rule baseline (D-41), the autoencoder (D-26): none changed the answer.
- **Add:** a link to page 9 (features and limits).

### Page 2: Reports and Reader (exists, update, biggest change)
1. **Report viewer:** pick or search an ACN (also filter by region, year, flight phase). Show the narrative only (never the synopsis), the analysts' codes, and the reader's out-of-fold labels with probabilities, side by side, agreeing labels highlighted.
2. **Evidence quotes (new, D-41):** for each predicted label, highlight the evidence sentence in the narrative, with its support score and whether the analysts coded that label. Caption: "the model's own evidence, not human-verified".
3. **Reader comparison table (update):** prevalence, keyword rules (the expert-style baseline for extraction), TF-IDF, DistilBERT (first run and fair run), the from-scratch Transformer (small and base, D-43), and the LLM prompt styles on the 200 dev reports (labelled dev only). Micro and macro F1 with 95% intervals; the paired tests against TF-IDF (TF-IDF stays the reader). Replace the stale line "a fair DistilBERT re-run is still pending".
4. **Per-class view:** F1 per label for the chosen reader, with support counts.
5. **Error analysis:** the causes of mistakes (catch-all label over-prediction, inferred human factors, conventions, noisy labels) from `phase1_error_analysis.md`.
6. **Bias and consistency by group (new, D-41):** pick a dimension (identified airport or not, FAA region, year, flight phase, facility, narrative length) and see micro F1 per group with intervals and the gap to all other reports. Highlight the two material gaps (primary problem on identified-airport reports 0.508 vs 0.700; human factor on the shortest narratives 0.416 vs 0.534). Caption: measures agreement with the analysts, not fairness to people.
7. **The LLM experiment panel:** three prompt styles with and without verification, dev set only, the result that TF-IDF beat every style, and why the LLM is not used for bulk labelling.
8. **Ceiling caveat:** human agreement not measured; F1 against noisy codes cannot reach 1.0.

### Page 3: Trends (exists)
- Filters: FAA region, hazard category, year range. Monthly report counts per category (Figure 1 style), classifier vs analyst factor shares per region-month (Figure 2 style).
- Notes on the page: counts of filed reports, not incidents; only a minority of reports have an identified airport; the 2020 volume drop.
- Optional: a simple trend direction per series with its interval, labelled as descriptive (feature 6 asks "increasing or decreasing"; the current page shows counts, not a test).

### Page 4: Knowledge Graph (exists, small update)
- Node-link view of the 49 labels (top-k edges by default; the graph is dense, D-28), coloured by axis (anomaly, contributing factor, human factor, hazard category); click a node for its degree and supporting counts.
- **Path finder:** pick two labels, run BFS, Dijkstra and A* (landmarks) side by side: path, cost, hops, nodes expanded. Each edge on the path lists its supporting ACNs (and, new, their evidence sentence).
- Example chain on the page (for example Weather -> Ground Event / Encounter -> runway ground safety).
- A* vs Dijkstra vs BFS table on 50 queries (same cost, 6.4 vs 25.2 nodes, BFS costlier on 39 of 50).
- Banner: association, not causation. Note: density is a property of 49 co-occurring labels; the value of the graph is the supporting reports.

### Page 5: Forecast (exists, update)
- Pick a region and a category. Show the probability from A, A+, A++, B **and the expert rules (new)** next to the series' base rate. Alaskan and Other: refusal with the reason.
- Pooled results table (PR-AUC, ROC-AUC, Brier with 95% intervals), base rate beside every metric; the no-model baselines.
- The B vs A+ and B vs A++ paired plot; sensitivity runs: k_sd 1.5, embargo 1, Other without weather, **and (new, D-39) fresh ASRS features and the longer test window**.
- **Expert-system baseline panel (new, D-41):** the 12 IF-THEN rules in plain words, the elevated rate at LOW, MEDIUM and HIGH levels (no ordering), and the result (no better than the base rate).
- Autoencoder ablation (no gain). Caveats on the page: 109 positives, weather one station per region, "only slightly above chance", HGB machine dependence.

### Page 6: Assistant (exists, update)
- Chat box calling `answer()`; example questions to click (report, link, forecast); a spinner while the index loads (cached).
- Each answer: the templated text, the cited reports as expandable cards (narrative, analysts' codes, **evidence sentence**), the graph path drawn, forecast rows with the base rate and caveat, or a refusal with its reason code.
- Citation-check badges: supported, not supported, cannot tell, with "by the analysts' codes" wording.
- A **known-failures panel** (the three test failures: "the reason for", the submarine question, requests about individuals) and a note that the answer step is a template, not an LLM (D-42).
- Works offline once the embedding model is cached.

### Page 7: Evaluation and Robustness (exists, update)
- Assistant test results: 27 of 30 decisions, 17 of 18 answered, 10 of 12 refused, citation precision by type (reports 100% by construction, graph edges 72%, forecast rows 100%), the hand-check (codes and a reading differ on 30%).
- **Robustness audit:** flip rates by axis and by edit type (reword, entity swap, typos, all), with the F1 change; reader TF-IDF only.
- **Bias by group (new): link to or embed the page 2 view.**
- **Hallucination and grounding:** the citation checker, the LLM evidence grounding on dev, and the **evidence deletion test (new, D-41)**.
- Autoencoder ablation; the verification result (filtering by support changes F1 by at most 0.002).
- Every table with its 95% interval and source.

### Page 8: Planner (exists, optional)
- Adjustable limits (K items, per region, per category, minimum reports), planning month selector, greedy vs exact solvers (plan score, nodes expanded), the plan with the evidence for each item, and the sensitivity of the plan to the limits.
- Banner: the limits are illustrative, there is no ground truth, the order is not a risk ranking (hindsight check: 19% of chosen items elevated vs 27% of all candidates).
- Not modelled: analyst time, urgency and staff expertise (state it on the page).

### Page 9: Features and Limits (new)
- **The 15 features** of the project in a table: what, how, status, and the page where it lives (from `docs/FEATURE_AUDIT.md`). One row (feature 11, the LLM and LangChain answer layer) says "skipped on purpose, D-42".
- **Known limitations** (from `docs/KNOWN_LIMITATIONS.md`): the loosened Phase 0 thresholds, weather one station per region, 109 positives, label noise, dense graph, and so on.
- **Decision log viewer:** searchable list of D-1 to the latest, each with its date and reason.
- **Reproduce:** the commands (`python -m pytest -q`, `python scripts/demo.py --auto`, `streamlit run app/Home.py`) and the list of data files that are not in git.
- **Optional:** a "Model lab" section with the from-scratch Transformer's architecture diagram (needs saved weights for an attention heatmap, which we do not have; do not promise it).

## 3. Data the dashboard needs on the machine (not in git)
`data/interim/asrs_clean.csv`, `data/processed/labels/labels_long.csv`, `data/processed/labels/region_month_shares.csv`, `data/processed/forecast/predictions.csv` (the pinned file),
`data/processed/graph/ahis_graph.json`, the retrieval index (`data/processed/assistant/embeddings.npy` and `meta.csv`), the reader prediction files under `data/processed/reader/`,
and the results files under `docs/results/`. The MiniLM embedding weights must be downloaded once beforehand.

## 4. How it is built and checked
- Streamlit and Plotly, local and offline. Install `streamlit>=1.46` (this Mac had 1.37).
- Logic in `src/ahis/dashboard/` with a test per function; pages in `app/pages/` stay thin. Cache the retrieval index with `st.cache_resource`.
- Same colour theme; B visually distinct; amber only for cautions.
- Pages must render without the gitignored data (clear missing-file messages) and with it.

## 5. The dashboard is ready when
1. All 9 pages open without an error on the machine that will be used on the day, with the data in place.
2. Every number on every page matches a results file (a test, as for the report).
3. Pages 2, 5 and 7 show the new results (fair DistilBERT, from-scratch Transformer, expert baseline, bias check, evidence quotes, nowcast and long-window analyses).
4. The stale text is gone (for example "a fair DistilBERT re-run is still pending").
5. Each caveat in section 0 is visible where it applies.
6. A second person has clicked through every page and the Assistant answers at least the example questions.
7. The dashboard tests pass (`python -m pytest -q -k dashboard`).
