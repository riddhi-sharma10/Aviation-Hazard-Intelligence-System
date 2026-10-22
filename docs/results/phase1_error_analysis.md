# Phase 1 error analysis - TF-IDF + logistic regression (dev set, 200 reports)

Method: error counts over all 200 dev reports (2023), plus a fixed random sample of 50 mistaken reports read
by hand (`docs/results/error_sample_tfidf_logreg.md`, made by `scripts/error_sample.py`). Dev only; the eval
set was not inspected. 197 of 200 reports have at least one wrong label somewhere, because a report counts as
right on an axis only if the whole label set matches exactly. Micro F1 is the fairer headline.

## What the counts say (TP = right label, FP = predicted but not in gold, FN = in gold but missed)
| axis | TP | FP | FN | biggest FP | biggest FN |
|---|---|---|---|---|---|
| anomaly | 398 | 99 | 85 | Deviation / Discrepancy - Procedural (47) | Inflight Event (14), ATC Issue (12) |
| contributing_factor | 294 | 99 | 124 | Human Factors (32), Procedure (26) | Procedure (37), Human Factors (21) |
| primary_problem | 128 | 72 | 72 | Human Factors (43) | Procedure (27), Ambiguous (12) |
| human_factor | 246 | 311 | 183 | Situational Awareness (63), Confusion (41) | Workload (28), Time Pressure (26) |

## Causes of mistakes (from the 50-report sample; one report can have several)
1. **Catch-all label over-prediction (model wrong).** "Deviation / Discrepancy - Procedural" is added to
   engine, electrical and wing-flap failures where ASRS did not code it (47 false positives, nearly half of
   all anomaly FPs). Same for Human Factors on primary_problem: 22 of 72 primary_problem errors are gold
   "Procedure" predicted as "Human Factors". The model learned that these words co-occur with the label and
   cannot tell when the analyst chose a different one.
2. **Human-factor labels are inferred, not stated (gold debatable / convention).** ASRS analysts add
   Workload, Time Pressure, Situational Awareness and Distraction from the whole story, often when the
   narrator never says so (e.g. an air-conditioning failure report coded Distraction + Time Pressure +
   Workload; a bird strike coded with no human factor at all). The model predicts 311 false and misses 183
   of 429 gold human-factor labels. We expect this axis to stay the weakest for any reader.
3. **Analyst conventions the text does not show.** Many "Aircraft" malfunction reports carry an extra gold
   "Human Factors" and/or "Procedure" contributing factor (the crew handled it) that the model leaves out;
   "MEL", "Chart or Publication" and "Airspace Structure" are coded when a document or airspace is merely
   involved. These are the same coding habits that held the LLM back (D-14).
4. **Label noise and ambiguity (gold debatable).** Several gold sets look inconsistent: a drone-search
   report coded Environment, a hazmat paperwork report coded Training + Troubleshooting. The primary_problem
   "Ambiguous" class (12 misses) is by definition a judgment call.
5. **Rare classes are missed.** Inflight Event, Ground Incursion, Airspace Violation and Physiological are
   under-predicted; they have few training examples.

## What this implies
- Ceiling: errors in categories 2 to 4 are not fixable by a better model alone. The optional two-person
  hand-labelling of 50 reports would measure this ceiling directly.
- For the knowledge graph, anomaly and contributing_factor labels (micro F1 about 0.76 and 0.69 on eval)
  are usable; human_factor edges (0.53) should be shown with their confidence, not as facts.
- Cheap next steps if time allows (none needs money): per-label thresholds tuned on val, class weights for
  rare labels. Neither is needed to finish Phase 1.
