# Aviation Hazard Intelligence System (AHIS): methodology, results and honest limits

Written for the course evaluators and anyone who reruns or extends the project. Real data only; nothing here comes from synthetic data. Every number carries its source in `docs/NUMBERS.md`, and `tests/test_phase7_numbers.py` checks each one against that source file. Team: Parth, Manya, Mehak, Riddhi (BMU B.Tech CSE end-term AI project).

**Review status.** This is a complete first version drafted in one pass from the results files and the decision log. The section-by-section review by a second teammate (plan 7C/7E) has not happened yet and is not claimed here.

## 1. The question and the answer in short

NASA ASRS holds free-text reports from pilots and controllers. Forecasting work on airport hazards mostly uses structured data (weather, traffic). We asked: **does a signal read out of the report text help predict which airport-region-months will have elevated hazard reporting, once the raw count of past reports is already known?** The comparison that decides it is Model B against Model A+, not B against A: A+ already carries what raw counts say.

The answer in this data is **no detectable gain**. Model B does not beat A+ or the human-coded control A++, in the main run or in any sensitivity run, and every model is only slightly above the base rate. We report it as a negative result. Around it we built a reader, a knowledge graph searched with A*, a grounded assistant that cites reports, and a small constraint planner. We found no prior work that tests exactly this comparison (prior art in section 12), but "we found no" is the most we claim.

Everything was done at zero cost (section 11): no money, API credits or subscription usage beyond one finished LLM experiment, and nothing after it.

## 2. Data

- **ASRS:** 51,322 reports cleaned (51,319 usable and indexed), narrative, analyst codes and month. Loader: `src/ahis/asrs/`. The analysts' codes (anomaly, contributing factor, primary problem, human factor) are the gold labels. They are noisy: analysts infer human factors that the text does not state.
- **NOAA weather and BTS traffic:** aggregated to FAA region and month, 2018-01 to 2026-05, no gaps. Weather is **one station per region** standing in for the whole region, a known weakness.
- **Resolved airports:** only 19.4% of reports have an airport we could resolve, so every region question rests on that subset.
- **Taxonomy v1 and the extraction schema v1.0 were frozen** (D-7b) against the real value counts. Eval sets were locked (D-10); nothing was tuned on the 500-report eval set.
- **Granularity:** the first go/no-go at airport level failed (1 of 600 series viable). We pooled airports into FAA regions and lowered the thresholds (D-4, D-2e). The final dataset has 16 series against a minimum of 15. This is a weakened pass, and we say so (section 10).

**Figures** (made by `scripts/trend_report.py`, from the real data; they are counts of filed reports, not of incidents).

![Reports per month in each hazard category, resolved airports in FAA regions, 2018 to 2026. Axes: month and reports per month.](results/figures/phase2_category_monthly.png)

*Figure 1. Reports per month for each hazard category, for the reports with a resolved airport. Volume fell sharply in 2020 and recovered only partly, so a count partly tracks filing volume. This is one reason the target compares a month with its own series' recent past (D-4) and not with a fixed level.*

![Share of reports per month carrying each of four contributing factors, analysts' codes against the classifier.](results/figures/phase2_cf_share.png)

*Figure 2. Monthly share of reports carrying each of four contributing factors, by the analysts' codes (blue) and by the out-of-fold classifier (orange). The classifier follows the level but smooths the month-to-month swings, which is why the text signal is weaker than the analysts' own codes (section 5). Source: Phase 2 labelling (D-17).*

## 3. The reader: extracting labels from a narrative

The reader reads **the narrative only**, never the synopsis (analyst-written, leaks the codes) or the ACN.

| reader (500-report eval set, micro F1) | anomaly | contributing factor | primary problem | human factor |
|---|---|---|---|---|
| prevalence (no reading) | 0.456 | 0.533 | 0.336 | 0.399 |
| keyword rules | 0.495 | 0.359 | 0.284 | 0.284 |
| DistilBERT (first run: 2 epochs, 256 tokens) | 0.722 | 0.692 | 0.720 | 0.498 |
| DistilBERT (fair run: 512 tokens, 4 epochs, best epoch on validation) | 0.725 | 0.700 | 0.716 | 0.508 |
| explicit small Transformer written from scratch, small (128 wide, 2 layers) | 0.727 | 0.666 | 0.682 | 0.504 |
| explicit small Transformer written from scratch, base (256 wide, 4 layers) | 0.723 | 0.679 | 0.662 | 0.497 |
| **TF-IDF + logistic regression** | **0.760** | 0.685 | 0.692 | **0.530** |

(source: `docs/results/phase1_f1_table.md`, with bootstrap intervals there). TF-IDF is the reader used everywhere downstream (D-16). The first DistilBERT run was not a fair test (2 epochs, 256 tokens, D-27), so it was repeated fairly on a free Colab GPU (full train split, 512 tokens so long reports are not cut, 4 epochs, best epoch chosen on the validation set; D-38). The fair run changes almost nothing (differences from the first run are within about 0.01, none significant) and the conclusion stands: against TF-IDF, DistilBERT is worse on anomaly (micro F1 difference -0.035, p < 0.001) and on human factor (-0.022, p = 0.04), and tied on contributing factor (+0.015) and primary problem (+0.024); it is never significantly better on micro F1. Its macro F1 on contributing factor is higher (+0.032, p = 0.014), so it may help on rare labels. TF-IDF stays the reader.

**An explicit small Transformer, written from scratch** (`src/ahis/reader/mini_transformer.py`: token and position embeddings, multi-head self-attention with a padding mask, residual connections, layer normalisation, a feed-forward layer, no pretrained weights; D-43) was trained on the same training reports at two sizes, up to 20 epochs with the best epoch chosen on the validation set. It is about as good as the pretrained DistilBERT on anomaly and human factor and a little worse on contributing factor (micro F1 difference -0.034 for the small one) and primary problem (-0.033), and it is below TF-IDF on anomaly (-0.032) and human factor (-0.026), significantly. So pretraining helped little on this task and no Transformer beat TF-IDF. One run per size and one seed.

Human ceiling: whether two analysts agree with each other was never measured (it needs two humans, optional item in `docs/PHASE1_CHECKLIST.md`). F1 against noisy codes has a ceiling below 1.0 that we cannot state.

For the downstream phases every report is labelled by cross-fitted TF-IDF (5 folds of whole months, D-17), so train and test reports get equally honest labels. On the 2024+ test split the labels reach micro F1 0.765, 0.688, 0.676 and 0.496 against the analysts' codes (anomaly, contributing factor, primary problem, human factor), in line with the held-out eval numbers, which is the check that no leakage was introduced (`docs/decisions.md`, D-17).

### The LLM experiment, and why it is not used

The LLM was evaluated once: Claude Sonnet 4.6, 200 dev reports from 2023, three prompt styles with a verification pass (600 runs), same harness as the baselines (D-14, `docs/results/phase1_llm_writeup.md`). **TF-IDF beat every LLM style on every axis.** On the dev set TF-IDF micro F1 was 0.812 (anomaly), 0.725 (contributing factor) and 0.499 (human factor), against 0.564 to 0.667, 0.588 to 0.615 and 0.397 to 0.447 for the LLM styles. The LLM is precise but under-labels (5.7 labels per report against 7.7 from the analysts) because it does not know the analysts' coding conventions. The verification pass changed micro F1 by at most 0.01. A second prompt, drafted from the dev errors, was never run as a result and is reported as the obvious next step, not a finding.

State plainly: the LLM was **not** run on the 500-report eval set or at scale. Bulk labelling, the graph, Model B's signal and the assistant use free trained or local models.

## 4. The knowledge graph and A*

Nodes are the 49 labels (contributing factors, human factors, hazard categories). An edge X to Y exists when Y co-occurs with X often enough, with at least 20 supporting reports, P(Y|X) at least 0.05 and lift at least 1.5 (D-28). Edge cost is -log P(Y|X). We wrote BFS, Dijkstra and A* (with landmark heuristic) by hand.

- On 50 random query pairs, A* with landmarks finds the same cost as Dijkstra on all 50 and expands 6.4 nodes on average against 25.2 for Dijkstra; BFS gives a costlier path on 39 of 50 (`docs/results/phase2_search_comparison.md`).
- The graph is **dense**: 765 directed edges (33% of the possible ones) in the Phase 2 comparison, 762 in the graph file the assistant uses, and 4 labels isolated. Paths are about 2 hops. This is a property of 49 labels that co-occur on real reports, not only of the filter. The value of the graph is the supporting reports on each edge, not path length.
- **A path shows association, not causation.** We do not claim causal discovery.

## 5. The predictor: the central experiment

**Series and target.** FAA region by hazard category: six regions and four categories, 16 viable series (Alaskan and Other dropped, D-19). A month is *elevated* if its report count exceeds the mean plus one standard deviation of the previous 12 months (D-4), so the target uses past data only. Test period 2024-01 to 2026-05: 29 months, 457 series-months, 109 elevated, base rate 0.239.

**Models, all on the same rows and folds.** A: weather and traffic through t-1 and month of year. A+: A plus lagged raw ASRS counts. A++: A+ plus lagged human-coded factor shares. B: A+ plus lagged text-classifier factor shares. Anything built from ASRS uses data up to t-7 (6-month filing lag, D-8). Rolling-origin backtest with an embargo, never random splits; the leakage tests are in `tests/`.

**Result.** Every model scores PR-AUC 0.25 to 0.29 against 0.24 for a model with no skill; the Brier scores (0.184 to 0.187) are barely better than the no-model base rate of 0.190. Paired (95% bootstrap intervals over whole test months), B minus A+ is a Brier difference of +0.0015 [-0.0074, 0.0109] for logistic regression and -0.0009 [-0.0075, 0.0060] for gradient boosting; all 16 paired comparisons have an interval containing 0 (`docs/results/phase3_forecast.md`, D-23, D-25). Only a gain larger than about 0.01 in Brier could have been seen.

**Sensitivity.** Four variants (main, k_sd 1.5, embargo 1, Other included without weather): 15 of the 16 headline cells read "no detectable difference". Nowhere does B beat A+. The one change goes against B (logistic regression with Other included: +0.0116 [+0.0024, +0.0213]); it is one cell among many with no correction for multiple looks and we do not know why (D-24).

**What it shows and does not.** With this reader, these features and this amount of data we found no detectable benefit from the text signal. It does **not** show that the text carries no information or that elevated months cannot be forecast.

## 6. Supporting modules

- **Autoencoder anomaly score** on weather and traffic as an extra feature: no detectable gain; Brier differences at most 0.002 and 11 of the 12 ablation intervals include 0. The score alone ranks elevated months at ROC-AUC 0.516 (`docs/results/phase4_summary.md`, D-26).
- **Robustness audit** of the reader on 200 dev reports: under combined rewording, entity swaps and typos, 15% of reports change their contributing-factor labels and 25% their human-factor labels (flip rates 0.150 and 0.250). Swapping runway numbers is nearly harmless. Small, rule-based, one reader.
- **Expert-system baseline** (hand-written IF-THEN rules on weather and traffic, written and hashed before any result and not tuned): it scores like the no-model base rate (PR-AUC 0.244, Brier 0.190), is not detectably different from Model A, and a higher rule level does not mean more elevated months (elevated rate 0.305 at LOW against 0.261 at HIGH) (`docs/results/phase4_expert_baseline.md`, D-41).
- **Bias check by group** (reader against the analysts' codes, 2024+ test reports): the reader is much worse at primary problem on reports with an identified airport (micro F1 0.508 against 0.700 for the rest, and these are the reports the regional series use) and at human factor on the shortest quarter of narratives (0.416 against 0.534 for the longest). This measures agreement with the analysts, not fairness to people (`docs/results/phase4_subgroups.md`, D-41).
- **Evidence quotes** for the labels (no LLM): removing the quoted sentence lowers a label's probability by 0.088 against 0.015 for a random sentence, the support score ranks right above wrong labels at ROC-AUC 0.706, and filtering by it changes micro F1 by at most 0.002, as the LLM verification pass did. No person has read the quotes yet (`docs/results/phase4_evidence.md`, D-41).
- **Reproducibility caution:** the gradient-boosting rows differ across machines (validation scores of two settings differ by about 0.001, moving test PR-AUC by about 0.03). Logistic regression reproduces exactly. The assistant and the demo read one pinned predictions file (D-26, D-31).

## 7. The assistant

Rule-based and free (D-29 to D-34): local MiniLM embeddings over the narratives (exact cosine search over 51,319 reports), a rule-based question router, fixed answer templates, graph evidence from A*, forecast evidence from the A+ control with its base rate and caveat, and a citation checker. No LLM. A refusal rule answers only when enough reports are similar enough.

**Evaluation.** 50 questions written before any assistant code existed: 20 dev (tuned on) and 30 test, frozen by hash and scored once.

| test measure (30 questions) | result |
|---|---|
| decisions correct | 27 of 30 (90%, interval 77% to 100%) |
| answerable answered / unanswerable refused | 17 of 18 / 10 of 12 |
| citations supported by the analysts' codes | 54 of 59 (92%): reports 35 of 35 (by construction), graph edges 13 of 18 (72%), forecast rows 6 of 6 |

**What it is not.** The feature plan named an LLM and LangChain for the answer step. We did not build them (D-42): the answer is a fixed template filled with the retrieved evidence, so the assistant cannot invent a report ID or a claim, and the zero-expense rule (D-15) rules out paid and hosted models. LLMs are covered by the Phase 1 experiment instead. A generated answer would need its own evaluation on new questions.

All 7 wording rules passed (no causal wording, base rate and caveat on every forecast, no series ranking). The hand-check of the checker (one reader, 40 claims, dev run) found the analysts' codes and a reading of the narrative differ on 30% of claims, so "not supported" means "not in the codes", never "not in the report". Source: `docs/results/phase5_assistant.md`.

## 8. The planner (stretch, a method demonstration)

A constraint-optimisation planner picks up to 5 series-months to investigate under limits (per region, per category, minimum reports), with three hand-written solvers (greedy, plain backtracking, an optimised search with forward checking, ordering and a bound), and a checker that every plan must pass. On the 29 test-period months the two exact searches reach the same best score in all 29; greedy is optimal in all 29 at the default limits but only in 18 of 29 or 20 of 29 months when region or category limits bind. The optimised search needs about 30 nodes where plain backtracking needs about 165,000.

**There is no ground truth, so no accuracy is claimed.** The limits are illustrative, the score is a rule, the plan changes when the made-up numbers move, and a hindsight check found the chosen items were not more often elevated afterwards (28 of 145, 19%) than all candidates (117 of 436, 27%). It gives no support for using the order as a risk ranking. Source: `docs/results/phase6_planner.md`, D-35.

## 9. Responsible AI and the failure cases

What did not work or is weak, each with its source:

- **B does not beat A+** (D-23, D-25) and the one sensitivity cell that went against B (D-24).
- **Forecasts are weak**, near the base rate. Per-series results are not a ranking: 5 to 9 positives per series, and the two model families disagree (rank correlation 0.41, `phase3_forecast.md`).
- **The autoencoder adds nothing** (D-26). **The graph is dense** (D-28).
- **Classifier noise:** micro F1 about 0.69 on contributing factors and 0.50 on human factors against noisy codes.
- **The assistant's three test failures** (`phase5_assistant.md`): "the reason for" was not a recognised phrase (a causal question wrongly refused), a submarine question was answered with seaplane reports because similarity cannot tell a missing topic from a related one, and a request for a pilot's name was answered with reports (no rule for requests about individuals). Two more refusals carried the wrong reason code. None was patched after the test. The same topic-absence failure shows on a dev question and is in the demo.
- **Not done:** the human ceiling estimate, a multi-station weather average, a second independent reader for the hand-check.

Responsible use: the system is a research demonstration on past, voluntarily filed reports, which are biased by who files and when. It must not be used to rank airports or regions, to forecast individual events, or to assign fault.

## 10. Limitations

The full list with how each was handled is `docs/KNOWN_LIMITATIONS.md`. The ones that change how to read the results: the go/no-go passed only after thresholds were lowered; the test has little power (109 positives, 62 at k_sd 1.5, below the project minimum so that run is a direction check only); weather is one station per region; Alaskan and Other are left out; the assistant evaluation is small with gold answers written by the person who built it; citation precision is measured against the codes, not the narratives; and only 19.4% of reports have a resolved airport.

## 11. The zero-expense rule and the decision log

D-15 (2026-10-20) set the rule: **no further LLM usage, API credits or paid calls**. The LLM experiment of section 3 is complete as it stands. The assistant and demo need no network after the first model download. The reasoning for every non-obvious choice is in `docs/decisions.md` (D-1 to D-36), each with its date.

## 12. Prior art and novelty wording

We found no prior work that (a) uses a classical search algorithm over an aviation causal graph to rank explanation paths, or (b) tests whether text-derived report signal improves forecasting once raw report counts are controlled for. Closest prior art, which we cite and do not claim to improve on: Zhang and Mahadevan 2019 (text and structured data fusion), AACKG (self-judgment verification), AI4AirSafe, arXiv 2604.13101 (aviation knowledge graphs with LLMs) and arXiv 2608.04697 (HaGen, scenario generation). See `docs/literature_review_draft.md`.

## 13. Future work

A fair Transformer re-run; a multi-station weather average; finer geography or more data to give the text signal a fairer test (our test could only see large effects); the LLM with the analysts' coding conventions in the prompt (never run); new assistant questions after adding the phrase forms the test exposed; a second reader for the citation hand-check; for the planner, limits and a score taken from real investigators and validated against what they did. The full list, with why each item was not done and what it needs, is `docs/FUTURE_WORK.md`; none of it is promised as a result.

## Reproduce

`python -m pytest -q`; `python scripts/demo.py --auto`; the commands for each artifact are in `docs/DEMO.md` and `docs/data_download_guide.md`.
