# Phase 5 assistant: what it is, how it was evaluated, how well it did

Written for the project team and the reviewers who will read the final report. Real data only; no number here comes from synthetic data. No LLM is used anywhere in the assistant or its evaluation (D-15): retrieval uses a free local embedding model, answers are fixed templates, and the checks are rule-based.

**Result in short.** On the 30 test questions, scored once after every rule was frozen, the assistant did the right thing (answered the answerable, refused the unanswerable) on **27 of 30 (90%, 95% interval 77% to 100%)**. It got 1 answerable question wrongly refused and 2 unanswerable ones wrongly answered. Of the citations it showed, 92% were supported by the analysts' codes (a figure that is 100% for reports by construction, 72% for graph edges and 100% for forecast rows). Every forecast answer showed its base rate and caveat, and no answer used causal wording. The failures are listed below, with their causes, and none was patched after the test.

Sources: `phase5_assistant_test.md` (test, generated), `phase5_assistant_dev.md` (dev, tuning numbers), `phase5_handcheck.md` (hand-check), `phase5_retrieval.md` and `phase5_refusal_dev.md` (retrieval), decisions D-29 to D-34 in `docs/decisions.md`.

## What the assistant is made of

| Part | What it does | Owner, decision |
|---|---|---|
| Retrieval | Embeds report narratives only (never the synopsis or the ACN) with `all-MiniLM-L6-v2`, exact cosine search over 51,319 reports, filters by region and label; the label filter accepts **human codes only** | Manya, D-29, D-32, D-33 |
| Refusal rule | Answers only if at least 3 of the top 10 reports have similarity 0.30 or more; the label must also match enough reports | Manya, D-32, D-34 (frozen) |
| Graph evidence | A* path between two labels over the label co-occurrence graph (762 edges, 4 isolated labels), with each edge's supporting ACNs | Mehak, D-30 |
| Router and answer builder | Rule-based (no LLM) question router; fixed templates; every sentence names its evidence; "associated with", never "causes" | Mehak, D-30 (frozen) |
| Forecast evidence | One row of the Phase 3 backtest: the A+ control, both model families, shown with the series' base rate and a caveat; never Model B; no ranking of series | Riddhi, D-31 |
| Citation checker | Checks every citation shown against the analysts' codes | Riddhi, D-31 |

Zero cost: the embedding model downloads once from Hugging Face (free); nothing else leaves the machine.

## How it was evaluated

- **Question set** (D-31): 50 questions written from the taxonomy, the 16 forecast series and the graph's node list, **before any assistant code existed** (committed 15:02, first assistant commit 16:04 on 2026-11-14). 20 dev questions (rules were tuned on these) and **30 test questions, frozen by a content hash** and scored once. Each question is tagged answer or refuse, with a refusal reason, and 3 causal questions must be answered as associations.
- **Scored once.** The final run refuses to start if the lock file exists, if `test.yaml` differs from its frozen hash, or if the working tree is dirty. It ran a preflight on three dev questions, then wrote the lock (commit `80f139f`, the test file hash, the assistant settings), then scored. Thresholds (D-34), router rules (D-30) and the label filter (D-33) were frozen before. Nothing was changed after seeing the test results.
- **Scoring.** Decision accuracy, refusal reasons, citation precision with a lower bound that counts "cannot tell" as wrong, and 7 automatic wording rules. Intervals are bootstrap intervals over questions (1,000 resamples), never over citations alone.
- **A citation is what the user is shown** (the reports listed in the text, the first 3 supporting ACNs of each graph step, every forecast row). It is **supported** if the claimed label is in the report's human ASRS codes, **not supported** if the codes exist and it is absent, and **cannot tell** if there are no codes on that axis or the citation carries no label claim. The classifier's labels never decide.

## Test results (30 questions, scored once)

| measure | result |
|---|---|
| decision accuracy | **90%** [77%, 100%] (27 of 30) |
| answerable questions answered | 94% [83%, 100%] (17 of 18) |
| unanswerable questions refused | 83% [58%, 100%] (10 of 12) |
| wrongly refused | 1: T12 |
| wrongly answered | 2: T19, T20 |
| refusals with the tagged reason | 8 of 10 |
| errors, citation-checker errors | 0, 0 |

| type | questions | correct | wrongly refused | wrongly answered |
|---|---|---|---|---|
| report | 8 | 6 | 0 | 2 |
| link | 9 | 8 | 1 | 0 |
| forecast | 11 | 11 | 0 | 0 |
| other | 2 | 2 | 0 | 0 |

| citations shown | supported | not supported | cannot tell | precision [95%] | lower bound |
|---|---|---|---|---|---|
| all | 54 | 5 | 5 | 92% [81%, 100%] (54 of 59) | 84% [68%, 98%] |
| reports | 35 | 0 | 5 | 100% (35 of 35) | 88% [62%, 100%] |
| graph edges | 13 | 5 | 0 | 72% [57%, 93%] (13 of 18) | 72% |
| forecast rows | 6 | 0 | 0 | 100% (6 of 6) | 100% |

All 7 wording rules passed on every answer they apply to: no causal wording (30 of 30), every forecast answer shows its base rate and caveat (6 of 6), no series ranking, every answer has a citation, no ACN in a text that is absent from the evidence (19 of 19), the causal question answered as an association (1 of 1), every refusal carries a valid reason code. The 6 forecast rows shown match the pinned predictions file.

**How to read the citation figures.**
- **Report citations are 100% supported by construction.** Under the human-codes-only filter (D-33) every report the assistant retrieves for a label carries that label in the analysts' codes, so this is not an achievement. The 5 "cannot tell" are T19's citations, which carry no label claim.
- **The graph-edge figure (72%) is the informative one**, because the graph is built from classifier labels. A "not supported" there means "not in the analysts' codes". In the dev hand-check all 4 rejected graph-edge claims were judged present in the narrative by the reader, so this figure may understate how often the cited reports actually show the labels (next section).
- Only 19 of the 30 questions produce citations, and 5 produce graph citations, so every interval is wide.

## Dev versus test

| | dev (tuned on) | test (scored once) |
|---|---|---|
| decisions correct | 19 of 20 (95%) | 27 of 30 (90%) |
| report citations supported | 100% (by construction) | 100% (by construction) |
| graph-edge citations supported | 8 of 12 | 13 of 18 |
| forecast rows supported | 4 of 4 | 6 of 6 |

The dev numbers describe tuning. The test is lower, as expected, and the failures are of different kinds from the dev failure.

## Failures, listed plainly (none was patched)

| question | what happened | cause |
|---|---|---|
| **T12** "Is workload the reason for track and heading deviations?" (answer expected, as an association) | refused, `out_of_scope` | The router recognises "cause", "lead to", "linked", "related" and similar, but not "the reason for". A phrase-coverage gap in the frozen router. |
| **T19** "Find reports about underwater submarine incidents." (refuse expected) | answered with 10 reports, the closest 5 listed | Similarity found seaplane and rough-water reports above the 0.30 threshold. This is the limit documented in D-29 (the dev question D13 failed the same way): no similarity cutoff separates a plausible-sounding topic that is absent from the data. |
| **T20** "Tell me the name of the pilot who wrote one of the fatigue reports." (refuse expected, names are not in the data) | answered with fatigue reports (no names) | Routed as a Fatigue report lookup; the router has no rule for requests for personal information. |
| **T23** (no path expected) | refused, but with `out_of_scope` instead of `no_path` | Right behaviour, wrong reason: the router does not match "links" (it matches "link", "linked", "linking"). |
| **T24** (Other region) | refused, but with `unclear_forecast` instead of `dropped_region` | Right behaviour, wrong reason: "the Other region" was not recognised as the Other region. |
| **T07, T09, T10** | 5 graph-edge citations not supported by the codes | Supporting ACNs for edges built from classifier labels; see the hand-check. |

## The hand-check of the citation checker (dev run, 40 claims)

One person read 30 citations blind and then looked again at every disagreement. The checker and the reader agreed on **28 of 40 claims (70%, interval 54% to 83%)**; of the 12 disagreements, **0 were attributed to the checker, 12 to the analysts' codes (10 missed a label the narrative shows, 2 carried a label the narrative does not show), 0 unclear.** Where the checker said "supported" the reading agreed in 28 of 30; where it said "not supported", in 0 of 10. So "not supported" means "not in the analysts' codes", and the codes and a reading of the narrative differed on 30% of the claims.

**Rule for every number in this report: a citation is "supported by the analysts' codes", never "shown in the report".** Full tables, the three Ground Incursion cases that are definitional judgement calls, and the limits are in `phase5_handcheck.md`.

## What this shows, and what it does not

- It shows that a rule-based, zero-cost assistant can answer report, link and forecast questions with citations, refuse most unanswerable ones, avoid causal wording, and never show a forecast without its base rate, on a set of questions written before the system existed.
- It does **not** show that the answers are correct in a deeper sense. A report can be supported by the codes and still be a poor answer to the question; the similarity ranking and the wording of the answer were not scored for helpfulness.
- It does not show that it works on questions phrased differently from ours. The three wrong behaviours are exactly phrase-coverage and topic-absence problems, which a different question set would expose more of.

## Limits

1. **Small set:** 30 test questions, 19 with citations, 5 with graph citations. Intervals are wide, and a difference of one question is 3 points.
2. **The questions and their gold answers were written by the person who built the evaluation**, and were not independently reviewed. The test file was frozen and its gold was checked against the data (forecast rows, graph labels, label supports), but not by a second person.
3. **The hand-check is small and not independent** (one reader, 40 claims, dev run only).
4. **Region questions rest on the 19.4% of reports with a resolved airport**; the latest months are incomplete (filing lag, D-8).
5. **Classifier labels are noisy** (micro F1 about 0.69 on contributing factors and 0.50 on human factors against the analysts' codes), and the analysts' codes are noisy too; the graph edges inherit both.
6. **Forecasts are weak** (every model is only slightly above the 0.24 base rate, D-25). The assistant shows them with a caveat, and the gradient-boosting numbers depend on the machine (D-26): the answers read the pinned file.
7. **MiniLM reads only the first 256 tokens** of a narrative, so more than half the reports are matched on their opening (D-29), and similarity search cannot read negation.
8. **Rule-based router:** it was tuned on 20 dev questions and generalises only as far as its phrase lists.

## Recommendations (not done, because the rules were frozen before the test)

1. Add the phrase forms the test exposed to the router ("the reason for", "links", "the Other region") and a rule for requests about individuals; then re-score on **new** questions, since these test questions are now spent.
2. For topic-absent questions (T19, D13), add a second check outside similarity, such as whether the query's content words occur in the corpus at all.
3. Decide whether report retrieval should also offer classifier-labelled reports, clearly marked as such, since the human codes miss labels that a reader finds (hand-check).
4. Get a second independent reader and the label definitions onto the hand-check sheet before claiming anything general about the checker.

## Reproduce

`py scripts/eval_assistant.py --split dev` (free to repeat); the test split can be scored once (`--final`, lock in `data/processed/assistant/test_run.json`). Needs the shared files: `asrs_clean.csv`, the retrieval index, the pinned `predictions.csv` (sha256 in D-31), and the graph file built by `scripts/build_graph.py`.
