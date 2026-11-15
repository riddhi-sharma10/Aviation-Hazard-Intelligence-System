# Phase 8 work plan: final polish

Source: `docs/ROADMAP.md` Phase 8 ("Rehearse the demo and Q&A, check every reported number has a source, label unbuilt items as future work"), the last two weeks before submission.
Written 2026-11-14. Decision ID: **D-37**. Phase 7 should be finished first: code and docs frozen, the report written, the demo working from a fresh clone. This phase changes **words and checks, not code**; the only code allowed is a bug fix that is written in D-37.

## Rules (from `CLAUDE.md`, D-15 and the earlier phases)

- **Every reported number has a source.** A number with no source is removed or re-derived, never kept "because it looked right".
- **Unbuilt means future work, and says so.** Nothing that was cut or never built may be described as done anywhere (README, report, slides, demo, answers in the viva).
- Zero cost and no LLM calls still hold. The wording rules still hold: "we found no...", association not causation, a forecast always shown with its base rate, no ranking of series as strongest or weakest, no number from synthetic data.
- No data, index or key in git. `python -m pytest -q` passes before every push. No new features: a new idea goes to `docs/FUTURE_WORK.md`.
- Write every decision in `docs/decisions.md` (D-37).

## Proposed split (role mapping was open in D-1; swap names if the team prefers)

| Person | Part |
|---|---|
| **Parth** | number audit lead, final repository check, submission package |
| **Manya** | Q&A on labelling, retrieval and the data; future-work list for her parts |
| **Mehak** | demo lead and rehearsals; Q&A on the graph, A* and the assistant |
| **Riddhi** | Q&A on the predictor and the evaluation methods; the limitations and negative results; checks the forecast wording everywhere |

---

## Phase 8A - Number audit (Day 1-4)

Files: `docs/NUMBERS.md` (started in Phase 7), optionally `scripts/check_numbers.py`.

- [x] Take **every number** in `docs/REPORT.md`, the slides if any, the README and the demo script, and give it a row in `docs/NUMBERS.md`: the number, where it appears, the source (a results file and table, or the command that prints it), the date checked and who checked it. **Done by tests rather than rows for README, DEMO, QA_PREP and FUTURE_WORK (see NUMBERS.md, verification status).**
- [ ] **Someone other than the author re-derives or re-reads each number** from its source. Mark it verified or fix it. Typical traps from this project: the old 118 positives (now 143, or 109 after D-19), the graph's 765 vs 762 edges, hgb numbers that differ across machines (quote the pinned file, D-26), **Open: no second person has re-read the rows. The headline numbers were recomputed from the saved files by tests/test_headline_numbers.py.**
  per-series figures built on 5 to 9 positives, intervals that were rounded, a base rate quoted without saying which period.
- [x] **Automated spot checks** for the headline numbers: a small script or test that recomputes from the pinned files (for example the 109 test positives and 0.239 base rate from `predictions.csv`, the B vs A+ Brier differences from `phase4_paired_tests.md`) and fails if the report and the source disagree. **tests/test_headline_numbers.py.**
  Do not re-run models for this; read the saved files.
- [x] **Terminology and units:** the same name for the same thing everywhere (A, A+, A++, B; elevated month; region versus airport; ACN), the same number of decimals, intervals always shown with their level (95%). **Interval level stated; names A, A+, A++, B and elevated month are used the same way; metrics use 3 decimals and Brier differences 4.**
- [x] Remove or rewrite any claim that cannot be traced, and list what was removed in D-37. **List in D-37.**

Done when: every number has a verified source in `docs/NUMBERS.md`, the spot-check script passes, and no untraceable claim is left.

## Phase 8B - Future work and unbuilt items (Day 2-5)

File: `docs/FUTURE_WORK.md`, plus edits in the README, report and `docs/PROJECT.md`.

- [x] List everything planned but not built, each with one line: what it is, why it was not done (time, cost rule, data), and what it would need. Start from what we already know: **docs/FUTURE_WORK.md.**
  the CSP planner (if cut), a multi-station weather average (`KNOWN_LIMITATIONS` item 2), the human ceiling estimate for the labels (item 5), the LLM at scale (item 6, zero-expense rule),
  the fair DistilBERT run and revisiting D-16 (items 7, D-27, if still pending), an Ollama paraphrase layer for the assistant, a bigger robustness audit (item 8), Other in the share table so Model B could be tested for it (D-24),
  and finer geography than FAA regions.
- [x] **Search every document for claims about unbuilt work** and fix them: `docs/PROJECT.md` still describes the original LLM extraction plan, `README.md` has a status table, `docs/ROADMAP.md` has statuses. Each unbuilt item is marked "future work" or removed. **README, CLAUDE.md, ROADMAP fixed; see D-37.**
- [x] The report's future-work section points to `docs/FUTURE_WORK.md` and does not promise results.
- [x] Check the claims the assistant and demo make about themselves match what was built (templated answers, no LLM, which question types, what it refuses).

Done when: `docs/FUTURE_WORK.md` exists, and nothing anywhere describes an unbuilt item as done.

## Phase 8C - Q&A preparation (Day 3-7)

File: `docs/QA_PREP.md`.

- [x] Write the **hard questions an examiner could ask** and a short, honest answer to each, with the source. Start with these (add more from the cross-review in Phase 7): **docs/QA_PREP.md, all 12 questions with sources.**
  1. Why did TF-IDF beat the LLM, and what exactly was tested (200 dev reports, prompt v1, D-14)?
  2. Why does Model B not beat A+, and what does that mean? What can the test not detect (only about 0.01 Brier or larger)? Is this proof the text signal is empty (no)?
  3. How did you prevent future leakage (the t-1 and t-7 lags, embargo, rolling origin, the leakage test that fails when a lag is broken)?
  4. Why FAA regions and only 16 series (the sparsity result, D-2e, D-19)? Why were Alaskan and Other dropped?
  5. One weather station per region: does that bias the comparison? (It affects all four models alike, so B vs A+ is not biased, but absolute quality is limited.)
  6. What is the target and why is it defined from past data only (D-4)? What if the threshold changes (k_sd 1.5, and only 62 positives)?
  7. Is the graph causal? (No: association from co-occurring classifier labels; A* is a search demonstration, its value is the supporting ACNs.) Why is it dense after the lift filter?
  8. How is the assistant grounded? What does it refuse? How do you know a citation supports the claim (human ASRS codes, the hand-check, the circularity caveat)?
  9. Why is the gradient-boosting result different on another machine (D-26)? Which file did you use?
  10. What did the zero-expense rule change, and what did it cost the project?
  11. What would you do with more time or data (the future-work list)?
  12. What failed, and what would you not claim?
- [ ] Each person writes answers for their area (see the table) and **reads the others' answers**, so anyone can answer any question at least at a high level. **Open: one author wrote all answers; no one else has read or corrected them.**
- [ ] **Two mock Q&A rounds**: first inside the team (each person asks the hardest question they can about someone else's part), then with someone outside the team who has not read the report. Log the questions that went badly and improve those answers. **Open: not held; the log table is empty.**
- [x] A one-page cheat sheet of the key numbers and their sources (taken from `docs/NUMBERS.md`) for the day. **At the end of docs/QA_PREP.md.**

Done when: `docs/QA_PREP.md` has an honest, sourced answer to every question, and two mock rounds are done and logged.

## Phase 8D - Demo rehearsal (Day 5-10)

Files: `docs/DEMO.md` (from Phase 7), `docs/REHEARSAL_LOG.md`.

- [ ] **Timed run-throughs**, at least three, each from a fresh start: decide who speaks and who types for each step, and keep to the time limit. Log the time and what went wrong after each. **Open: only automated runs (61 to 77 s) were made; no human run-through.**
- [ ] **Failure drills:** run the demo with the network off, with one artifact missing (index, graph, predictions), with a slow laptop, and with the fallback transcript only. Everyone must know what to say and do in each case. **Open: network off, one artifact missing and fallback transcript were done; a slow laptop was not. See docs/REHEARSAL_LOG.md.**
- [ ] **Run it on the machine that will be used on the day**, with the exact Python and packages (`python` versus `py` can differ), the data files and the artifacts in place. Close other programs; check the screen size and font size. **Open: needs that machine.**
- [ ] Check the demo's claims line by line against the report: the numbers shown on screen match `docs/NUMBERS.md`, the refusal and the reframed causal answer behave as written, every forecast shows its base rate. **Open: the figures are checked by tests; a second reader has not read the spoken script.**
- [x] Prepare the **opening one-minute summary** (the question, the method, the honest result) and the **closing slide** (what worked, what did not, future work). **In docs/QA_PREP.md.**

Done when: three timed run-throughs are logged and each person can run and explain any step; the failure drills have been done.

## Phase 8E - Final repository check and submission package (Day 8-12)

- [x] **Fresh clone one last time** on a clean machine or folder: install from `requirements.txt`, `python -m pytest -q` (record the count), run the demo, open every link in the README and the report (no dead file paths). **642 passed, 2 skipped; demo output identical; no dead paths (tests/test_docs_links.py).**
- [x] Repository hygiene: no CSV, index or embedding file tracked (`git ls-files`; note `docs/ceiling/sheet.csv` is a tracked, intentional file from Phase 1), no key or `.env`, no scratch or stray root files, `.gitignore` correct, no huge files.
- [x] Final shared docs match each other: `README.md` status table, `docs/ROADMAP.md`, `CLAUDE.md` "Current phase", `docs/PROJECT.md` banner, `docs/KNOWN_LIMITATIONS.md`, the decisions log (D-1 to D-37, none duplicated).
- [ ] **Submission package** in the format fixed in Phase 7 (D-36): the report, the code archive or link, the demo recording or transcript, the slides if required. Put a copy on the shared Drive as a backup, and agree who submits and who checks the upload. **Open: format and submitter are not known (D-36).**
- [ ] Final tag or release only if the team decided it in Phase 7. Tell everyone the freeze is final: from now on only a fix for a real bug, written in D-37 with the reason. **Open: v1.0 was made in Phase 7 on an earlier commit; the freeze is not declared final because the freeze date is unknown.**
- [x] Write **D-37**: what was audited, what was removed or corrected, what was labelled future work, the final test count, the submission contents.

Done when: a fresh clone passes the tests and runs the demo, the shared docs agree, the package is submitted and backed up, and D-37 is written.

---

## Order of work (the last two weeks before submission; exact dates once the submission date is confirmed in Phase 7)

| Days | Work |
|---|---|
| 1-4 | 8A number audit (second readers verify each row) |
| 2-5 | 8B future work and unbuilt-claims sweep |
| 3-7 | 8C Q&A answers, then two mock rounds |
| 5-10 | 8D timed rehearsals and failure drills |
| 8-12 | 8E fresh clone, hygiene, package, D-37 |
| last 2 days | buffer: only fixes for real bugs |

## Risks to watch

- **Changing numbers late.** If any result is re-run, every place the old number appears must be updated and re-checked. Prefer not to re-run. Quote the pinned files.
- **Claims that drift.** The README, the slides and the spoken demo are easy places for a cut feature to sound built. The audit in 8A and 8B is the control.
- **Rehearsing too late or only once.** The first run-through always finds a problem. Start 8D by day 5.
- **Everyone knowing only their own part.** Examiners ask across the project. Cross-reading in 8C is not optional.
- **Last-minute features.** None. A new idea goes to `docs/FUTURE_WORK.md`.
- **Single point of failure on the day.** Keep the fallback transcript, a backup of the data and artifacts on a second device, and a second person who can drive the demo.
