# Future work: planned or possible, not built

Written for the team and the examiners. Nothing on this list is built, and nothing here is promised as a result. Each line says what it is, why it was not done, and what it would need. Anything not on this list and not in `docs/REPORT.md` was not done either. A new idea goes here, not into the code (Phase 8 rule).

| # | Item | Why it was not done | What it would need | Source |
|---|---|---|---|---|
| 1 | **A fair DistilBERT run** (full train split, 512 tokens, 4 epochs, best epoch on validation), then revisit D-16 | The first run was not a fair test; the re-run needs a GPU (Colab) session and was not scheduled | One Colab run, then the paired test on the eval set. Until then we do not claim a Transformer cannot beat TF-IDF | D-16, D-27 |
| 2 | **A human ceiling estimate** for the labels (how well two analysts agree) | Needs two humans labelling 50 reports each; an LLM may not stand in for them (D-15) | Two teammates and about 20 minutes each with `scripts/ceiling.py` and `docs/ceiling/` | PHASE1_CHECKLIST, KNOWN_LIMITATIONS 5 |
| 3 | **The LLM at scale**, and the second prompt that gives the model ASRS's coding conventions | The zero-expense rule (D-15); the LLM was run only on the 200 dev reports | Budget or a free local model that fits a laptop; run once on the eval set unchanged and compare | D-14, D-15, KNOWN_LIMITATIONS 6 |
| 4 | **A multi-station weather average** per region | Needs a new data download and a crosswalk of stations | NOAA download for more stations per region; rerun Phase 3 with the same folds | KNOWN_LIMITATIONS 2 |
| 5 | **Finer geography than FAA regions**, or more years of data | The airport-level sparsity check failed (1 of 600 series viable); only 19.4% of reports have a resolved airport | More reports, or a better airport resolver; then redo the sparsity check | D-2e, D-4, KNOWN_LIMITATIONS 1, 11 |
| 6 | **Other in the share table**, so Model B could be tested for it | Other has no weather and no shares; the sensitivity run could only use A+, A++ and a flag | A defensible weather source for reports with no airport, which may not exist | D-24 |
| 7 | **A bigger robustness audit** (more reports, more edit types, the Transformer) | Time; the audit is 200 dev reports, rule-based, TF-IDF only | A larger sample, a paraphrase model that is free to run, and the fair Transformer from item 1 | D-26, KNOWN_LIMITATIONS 8 |
| 8 | **An Ollama paraphrase layer** for the assistant, with a check that it adds no ACN and no number | Cut first in the plan; the assistant uses fixed templates and no LLM | A local model, the no-new-evidence check, and a re-run of the assistant evaluation on new questions | ROADMAP Phase 5, phase5.md |
| 9 | **New assistant questions and router fixes** for the failures the test exposed ("the reason for", "links", "the Other region", requests about individuals, topics absent from the data) | The rules were frozen before the test, and the 30 test questions are now spent | Add the phrase forms and a rule for individuals, plus a second check for absent topics; score on a new, independently written question set | phase5_assistant.md |
| 10 | **A second, independent reader for the citation hand-check**, and a decision whether report retrieval should also offer classifier-labelled reports | The hand-check had one reader and 40 claims | A second reader and the label definitions on the sheet | phase5_handcheck.md |
| 11 | **Planner with real inputs:** limits and a score from the people who would use it, and a check against what investigators actually did | There is no ground truth and the limits are made up | Access to investigators or their decisions; then a validated score. Today the planner is a method demonstration | D-35, phase6_planner.md |
| 12 | **A graph that is less dense**, or one built on analyst-confirmed co-occurrence instead of classifier labels | The graph is dense because 49 labels co-occur on real reports (D-28) | A stricter edge rule or a different graph design; A* would then matter more | D-28 |
| 13 | **A multiple-comparison correction and more test months** for the predictor | One test period with 109 positives; many comparisons without correction | More months (time passes), then re-run with the pinned design | phase3_forecast.md |
| 14 | **A second machine and a second reader** for the demo and report (Phase 7 items) | They need other people | Teammates; see D-36 | D-36 |

## What the project does not claim

It does not claim that the text signal is empty, that elevated months cannot be forecast, that a graph path is a cause, that the planner is useful, or that a Transformer cannot beat TF-IDF. Each of those is either a limit of this data and this reader, or open work above.
