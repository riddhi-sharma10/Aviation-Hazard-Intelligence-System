# Phase 1 write-up: the LLM reader experiment

**Question.** Can a prompted LLM read an ASRS narrative and reproduce the analysts' labels better than
cheap trained models?

**Setup.** `claude-sonnet-4-6`, 200 dev reports (2023), narrative text only (no synopsis, no ACN). Three
prompt styles written before any result was seen: zero-shot, few-shot (examples from the train split) and
structured output, each with and without a verification pass (threshold 0.5). Scored against ASRS analyst
codes with the same harness as the baselines (micro / macro / per-class F1, bootstrap CIs, paired tests).
Table: `docs/results/phase1_dev_f1_table.md`.

**Result.** TF-IDF + logistic regression beat every LLM style on every axis on the dev set. The LLM is
precise (about 0.67 to 0.70 micro precision on human_factor) but under-labels: 5.7 labels per report against
7.7 from the analysts, so recall is low (about 0.3). Few-shot beat zero-shot on anomaly and human_factor
(p < 0.04). Verification changed micro F1 by at most 0.01 because the model rarely asserts unsupported
labels. Structured output added nothing.

**Why.** The analysts follow coding conventions (add Human Factors, Procedure, Workload when the crew handled
an event) that a model told only the label names cannot know; a trained classifier learns them from 32,000
coded reports. See `phase1_error_analysis.md`: the same conventions explain most of TF-IDF's remaining errors.

**Limits to state plainly.**
- The LLM comparison uses the 200-report dev set only; the LLM was not run on the 500-report eval set.
- A second prompt (v2: label definitions plus "label inclusively") was drafted from the dev errors. Partial
  v2 runs exist (`llm_few_shot_v2` 200 reports, `llm_zero_shot_v2` 125 reports). Because v2 was written after
  looking at dev errors, it is not a fair test and must not be quoted as a result. On dev, v2 few-shot
  (human_factor micro F1 0.52 on coded reports) closes much of the gap to TF-IDF (0.54) on recall,
  which supports the "give the model ASRS conventions" next step.
- No further LLM runs are planned (D-15).

**Next step if the project ever has LLM budget.** Run v2 on the eval set, unchanged, and compare.
