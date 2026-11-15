# Phase 5 hand-check of citations

Blind reading of 30 citations (40 claims) drawn from the DEV run, seed 42, by the project member who owns the evaluation. The reader saw only the narrative and the claim, never the checker's verdict, the analysts' codes or the classifier's labels. Intervals resample items (a graph citation has two claims that belong together). With this few claims every interval is wide.

Three kinds of item: **report** and **graph_edge** citations as the assistant gave them on the dev questions, and **control** citations. Under the human-codes-only filter (D-33) every real report citation is supported by the codes, so the real sample alone cannot show whether the checker finds a miss; controls are reports the old filter would have given whose codes lack the label. Controls are not part of any citation precision.

## Agreement between the checker and the reader

| measure | result |
|---|---|
| claims on which checker and reader agree | 28 of 40 = 0.70 [0.54, 0.83] |
| Cohen's kappa | -0.09 [-0.19, 0.00] |
| checker said supported, reader also said supported | 0.93 [0.83, 1.00] (of 30) |
| checker said not supported, reader also said not supported | 0.00 [0.00, 0.00] (of 10) |

Rows are the checker's verdict, columns the reader's:

| checker \ reader | supported | not supported | cannot tell |
|---|---|---|---|
| supported | 28 | 2 | 0 |
| not_supported | 10 | 0 | 0 |
| cannot_tell | 0 | 0 | 0 |

| kind | claims | agree | checker supported | reader supported |
|---|---|---|---|---|
| report | 14 | 12 | 14 | 12 |
| graph_edge | 20 | 16 | 16 | 20 |
| control | 6 | 0 | 0 | 6 |

## Disagreements, listed plainly

| item | kind | question | ACN | label | checker | reader | side wrong | note |
|---|---|---|---|---|---|---|---|---|
| H01 | control | D04 | 2000242 | Ground Incursion | not_supported | supported | codes | second look: Aircraft conflict while taxiing created an immediate ground collision hazard. Ground Incursion was missing from the analyst codes. |
| H02 | control | D03 | 1749028 | Ground Excursion | not_supported | supported | codes | second look: Aircraft lost control during an aborted takeoff and slid into a cattle fence. |
| H04 | control | D03 | 1723794 | Ground Excursion | not_supported | supported | codes | second look: Aircraft veered off the paved surface into grass during rollout and struck an electrical meter. |
| H07 | graph_edge | D05 | 1630870 | Workload | not_supported | supported | codes | second look: Controllers worked multiple positions with inadequate breaks and understaffing. Workload was omitted from the codes. |
| H08 | graph_edge | D05 | 1767595 | Fatigue | not_supported | supported | codes | second look: The narrative explicitly states that both controllers were fatigued. |
| H11 | control | D01 | 1903057 | Fatigue | not_supported | supported | codes | second look: Fatigue is explicitly discussed multiple times and directly affects the reported situation. |
| H12 | report | D04 | 1605855 | Ground Incursion | supported | not_supported | codes | second look: Taxi-route confusion occurred, but there is no clear ground incursion. The analysts assigned an unsupported Ground Incursion code. |
| H20 | control | D03 | 1935544 | Ground Excursion | not_supported | supported | codes | second look: A ground-loop event occurred on wet, soft ground. |
| H24 | graph_edge | D08 | 2232533 | Staffing | not_supported | supported | codes | second look: The narrative explicitly identifies inadequate staffing as the reason for unsafe combined operations. |
| H25 | graph_edge | D05 | 2266855 | Workload | not_supported | supported | codes | second look: The pilot describes being busy, task-saturated and struggling to manage several simultaneous demands. |
| H27 | report | D01 | 1972632 | Fatigue | supported | not_supported | codes | second look: The report explicitly states: "This was not a fatigue issue." The assigned Fatigue code is incorrect. |
| H28 | control | D04 | 1479244 | Ground Incursion | not_supported | supported | codes | second look: Two aircraft encountered a serious taxiway collision conflict. Ground Incursion was missing from the analyst codes. |

## Second look: which side was wrong

All 12 disagreements were looked at again with the narrative, the analysts' codes and the checker's verdict side by side (`annotate`). The original verdicts were not changed.

| attributed to | claims |
|---|---|
| the checker | 0 |
| the analysts' codes (wrong or missed a label) | 12 |
| unclear | 0 |
| not yet annotated | 0 |

By direction: not_supported -> supported: 10; supported -> not_supported: 2.

## Forecast rows (checked mechanically, not read)

The percentages and the outcome in the answer text compared with the pinned predictions file:

- D09 `forecast:Eastern|procedural_deviation|2025-03`: matches the file
- D10 `forecast:Southern|airspace_atc_conflict|2024-08`: matches the file
- D11 `forecast:Western-Pacific|altitude_track_deviation|2025-06`: matches the file
- D12 `forecast:Great Lakes|procedural_deviation|2024-10`: matches the file

<!-- manual section: written by hand after the final scoring; `scripts/handcheck.py score` keeps everything below this line -->

## Interpretation, limits and recommendations (written by hand after the final scoring, 2026-11-15)

### The numbers

- First scoring: the checker and the reader agreed on **28 of 40 claims = 70%** [54%, 83%], with **12 disagreements**.
- Second look (`annotate`, the narrative, the analysts' codes and the checker's verdict side by side, decisions entered by the project member who did the reading): **checker wrong 0, analysts' codes wrong or missing a label 12, unclear 0.** Ten were claims the checker rejected because the label is not in the codes while the reader found it in the narrative; two were claims the checker accepted because the label is in the codes while the reader did not find it in the narrative (H12 and H27). The original 40 verdicts were not changed.

### What the data support

1. **Where the checker said "supported", the reading agreed in 28 of 30 claims (93%).** Where it said "not supported", the reading agreed in **0 of 10**, and every one of those 10 was attributed to the codes. In this sample "not supported" therefore meant "not in the analysts' codes", and the narrative showed the label anyway.
2. **The analysts' codes and a reading of the narrative disagreed on 12 of 40 claims (30%).** The codes are not a complete, exact record of what a narrative shows. This fits `KNOWN_LIMITATIONS.md` item 5 (human codes are noisy, the F1 ceiling is below 1.0).
3. **Citation precision measured against the codes is lower than narrative-level support in this sample.** Graph edges: 16 of 20 claims supported by the codes, 20 of 20 found in the narratives; reports: 14 of 14 by the codes (by construction, D-33), 12 of 14 found in the narratives. These narrative-level figures come from one reader, so they are indications and not estimates.
4. **For the 4 rejected graph-edge claims the reader found the label.** Those edges are built from classifier labels, so in these 4 cases the classifier agreed with the reading and the codes did not. With 4 claims this says nothing general about the classifier.
5. **H27 is the known negation limit.** The narrative says "This was not a fatigue issue" and the analysts' codes carry Fatigue. The narrative also says "We were not fit for duty after this event" (attributed to adrenaline). The decision that the code is wrong rests on the explicit denial; it is a judgement call.
6. **The 4 forecast answers match the pinned predictions file** (checked mechanically against the text the user is shown).

### Uncertainty to keep (Ground Incursion: H01, H12, H28)

- **H01 and H28** describe two aircraft stopping sharply to avoid a collision on taxiways. Neither describes the reporter's aircraft entering a runway or ignoring a hold-short instruction (in H28 "we were not given any hold short instructions"). The analysts coded ATC Issue and Conflict. A taxiway conflict can reasonably be coded as a conflict; whether it is also a formal **Ground Incursion** depends on ASRS's own definition of that category, which the reading sheet did not give. The reader used the plain meaning of the words. So "the codes missed it" is a definitional judgement here, not an established omission.
- **H12** describes confusion about a taxi route and a gate change after landing, with no incursion described. The analysts' Ground Incursion code may rest on something outside the narrative or on a different reading. "The code is wrong" rests on the absence of a described incursion.
- **Sensitivity, not a recorded result:** if H01, H12 and H28 were counted as unclear, the breakdown would be 9 codes, 0 checker, 3 unclear. The finding that the checker was never judged wrong would not change.

### Limits of this manual evaluation

1. **One person did the reading and the second look.** The second look can only confirm or revise the first judgement; all 12 were confirmed, and the reader never answered "cannot tell". It is not an independent check.
2. **The reader judged 38 of 40 claims as shown**, so Cohen's kappa (-0.09) is nearly uninformative; use the agreement rate and the two confirmation rates.
3. **Small and not representative:** 30 citations, 40 claims, the dev run only, intervals wide. Graph edges with a rejected end were included first; controls are reports retrieved for a label query, so they were likely to mention the label; the report sample is spread over 4 questions.
4. **The sheet did not define the labels.** The reader used the plain meaning; ASRS categories have specific definitions.
5. **The analysts may have had information the narrative does not show** (ASRS analysts can contact the reporter), so disagreement with a reading of the narrative alone is not necessarily a code error.
6. **The reader knew 6 of the 30 items were controls**, so could guess that about one in five is a miss.
7. **The narrative was read in full, but the assistant shows only 400 characters.** Support was judged on the whole narrative, not on what the user sees.
8. **The reading was done in one short session** (the file timestamps suggest about 20 minutes for about 10,500 words), so a careful reading of every narrative cannot be assumed. A second reader would address this.
9. The reasons in the "note" column are the reader's own and were not independently verified.

### Recommendations (only what the evidence supports)

1. **Keep the checker's rule and its wording.** "Supported" means "in the analysts' codes", never "shown in the report"; the write-up must say so each time precision is quoted.
2. **Report two things together:** precision against the codes (what the checker measures) and the narrative-level result of this hand-check with its n, its single reader and its limits.
3. **Before any general claim, repeat the hand-check** with a second independent reader, a larger sample, and the ASRS definitions of the labels printed on the sheet.
4. **Read the classifier-versus-codes F1 as partly a measure of code noise.** A human ceiling estimate (also open in `KNOWN_LIMITATIONS.md`) would quantify it.
5. **Negation** (H27, and D-29's "this was not a fatigue issue" reports) is a known weakness of similarity search and of any label-from-text approach; a negation-aware check is future work, not done here.
6. **No change to the checker or the classifier is made or proposed** on the strength of 40 claims from one reader.
