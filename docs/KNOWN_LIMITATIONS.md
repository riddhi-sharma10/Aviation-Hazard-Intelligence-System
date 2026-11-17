# Known limitations (Phases 0-7): state these in the final report

Written 2026-11-04 after the audit. Each item says what it affects and what we did about it.

1. **The Phase 0 go/no-go was passed after the thresholds were lowered (D-4).** The first check at airport level was NO-GO
   (1 of 600 series viable). We then pooled airports into FAA regions and lowered the thresholds (30 -> 15 viable series,
   150 -> 75 pooled test positives, 8 -> 5 regions). The final dataset has 16 series (minimum 15) and 109 test positives; at
   k_sd 1.5 only 62 (below 75). Meaning: the B vs A+ test has little power and can only see Brier gains larger than about 0.01.
   Say "no detectable gain", never "no signal".
2. **Weather is one airport per region.** `weather_region_month.csv` uses one station (ORD, EWR, DEN, CLT, IAH, SFO, STL, BOS)
   to stand for a whole FAA region; the loader's own note says it should become a multi-station average. Model A (and
   therefore A+, A++, B, which all contain A) uses this weaker input. It affects all four models alike, so B vs A+ is not
   biased by it, but absolute forecast quality is limited. Not fixed (needs a new data download).
3. **Alaskan and Other are excluded from the main comparison (D-19).** Alaskan: about 37 reports, no viable series. Other (86% of
   reports) is the bucket of reports with no identifiable airport, so it has no weather. A sensitivity run keeps Other without
   weather (D-24).
4. **Tree-model (HistGradientBoosting) results depend on the machine.** The validation scores of the depth-2 and depth-3 settings
   differ by about 0.001, so another machine can pick the other setting (A+ hgb test PR-AUC 0.293 vs 0.264). Quote hgb numbers
   from one fixed run and say so. Logistic regression reproduces exactly. Conclusions do not change.
5. **Human ASRS codes are the gold labels and are noisy.** Human-factor labels are inferred by analysts, not stated in the text,
   so the human_factor axis is capped well below 1.0 (best micro F1 about 0.53). The human ceiling estimate was not measured.
6. **The LLM was tested on the 200-report dev set only, with prompt v1** (D-14, D-15). It was not run on the 500-report eval set
   and not at scale (zero-expense rule). Partial prompt-v2 runs were removed from the tables (D-27).
7. **Reader comparison:** TF-IDF is the reader. The fair DistilBERT run (full train, 512 tokens, 4 epochs, one seed, one setting) was done
   (D-38) and still does not beat TF-IDF on micro F1. It was lightly tuned (epoch only), so say "did not beat TF-IDF", not "cannot".
8. **Robustness audit is small and rule-based** (200 dev reports, TF-IDF reader only), see `results/phase4_summary.md`.
9. **Graph edges show association, not causation** (CLAUDE.md). Paths come from co-occurrence of classifier labels.
10. **The knowledge graph is dense even after the lift filter** (765 of 2,352 possible edges in the Phase 2 comparison and 762 in the graph file the assistant uses, paths about 2 hops, D-28). With 49 labels
    that co-occur on real reports this is a property of the data. A* is correct and expands about 4x fewer nodes than Dijkstra, but the graph
    is a modest demonstration; its value is the supporting ACNs on each edge.
11. **Only 19.4% of reports have a resolved airport**, so every region question (forecast series, assistant region filters) rests on that subset; the latest months are incomplete because reports are filed late (D-8).
12. **The assistant evaluation is small and its gold answers were written by the person who built the evaluation.** 30 test questions (19 with citations, 5 with graph citations), intervals wide, no independent review of the gold. The test questions are now spent: new rules need new questions.
13. **Citation precision is measured against the analysts' codes, not against the narratives.** Report citations are 100% supported by construction (human-codes-only label filter, D-33), so that figure is not an achievement; graph edges 72% on the test. A dev hand-check (one reader, 40 claims) found the codes and a reading of the narrative differ on 30% of claims (the checker was never judged wrong; the codes were). Quote it as "supported by the analysts' codes", never "shown in the report".
14. **The router is rule-based and phrase-limited.** The test exposed "the reason for", "links" and "the Other region" as unrecognised, and there is no rule for requests about individuals (D-30 frozen, not patched).
15. **Similarity search cannot reject a plausible-sounding topic that is absent from the data** (dev D13, test T19), cannot read negation, and the embedding model reads only the first 256 tokens of a narrative (D-29).
16. **The investigation planner (Phase 6) has no ground truth and illustrative limits.** K, m, n, s, the window and the weights are made up, the score is a rule and not a measure of risk, and nothing validates a plan against real investigations. Its hindsight check gave no support for the order as a risk ranking (28 of 145 chosen series-months elevated next month against 117 of 436 for all candidates). Report it as a method demonstration.
17. **The planner's candidates are 7 to 9 months old** (filing lag, D-8), rest on 3 to 11 reports each (noisy excess over a small baseline), overlap between consecutive planning months (the 29 evaluation plans are not independent), and use the classifier's labels for the theme term. The problems are small (at most 36 eligible items), so the solver comparison is a demonstration and not a scaling result.
18. **The report and the demo have been checked by their author only.** The numbers are checked by a test against their source files, and the demo was run on one fresh clone on one Windows machine, but no second person has read the report or run the demo on another machine (D-36). The submission date and hand-in format are not recorded.
19. **The demo shows one known failure on purpose** (a question about a satellite and a spacecraft is answered with drone reports, D-29). It also needs the shared data files, the retrieval index and the cached embedding weights; none is in git.
20. **The assistant has no LLM and no LangChain** (D-42). Its answers are fixed templates over retrieved evidence. This is a deliberate choice under the zero-expense rule, and the feature list's wording ("provide the evidence to an LLM") is therefore only partly met.
