# Phase 7 work plan: integration and pre-submission

Source: `docs/ROADMAP.md` Phase 7 ("One end-to-end demo flow, methodology and results write-up, honest failure cases, code and docs pushed. The write-up states the zero-expense rule and why the LLM was evaluated but not used
for bulk labelling (TF-IDF beat it on ASRS's own codes; D-14).") and `docs/KNOWN_LIMITATIONS.md`. Written 2026-11-14, before Phase 5 is finished. Decision ID: **D-36** (D-29 to D-34 were used by Phase 5, D-35 is Phase 6).
Weeks 11 and 12 of the roadmap. The project code freeze is Dec 10 (`docs/PHASE2_3_PLAN.md`); Phase 7 must finish its code before that and its writing soon after.

This phase builds nothing new in the science. It joins what exists, writes it down honestly and makes sure someone else can run it.

## Rules (from `CLAUDE.md`, D-15 and the earlier phases)

- **Zero cost, no LLM calls.** The write-up states the zero-expense rule and why the LLM was evaluated once on the 200-report dev set but not used for bulk labelling (D-14, D-15).
- **Report negative results as plainly as positive ones.** Phase 3 (B does not beat A+), the sensitivity cell that went against B, the DistilBERT status and the weak forecasts all go in.
- **Wording for novelty:** say "we found no...", never "nobody has...". Cite prior art honestly: Zhang & Mahadevan 2019 (text and structured fusion), AACKG (self-judgment verification), AI4AirSafe, arXiv 2604.13101 (aviation knowledge graphs with LLMs), arXiv 2608.04697 (HaGen, scenario generation).
- A graph path shows association, never causation. Do not claim causal discovery. Never rank series as strongest or weakest. Never show a forecast without its base rate.
- **Never report numbers from synthetic data.** The demo runs on the real data only.
- No data, index, embedding file or key goes into git. Anything a demo needs that is gitignored must be reproducible from a documented command or shared over Drive.
- Every number in the write-up comes from a file in `docs/results/` or a command that prints it. Phase 8 checks this, so write the source next to each number now.
- `python -m pytest -q` passes before every push. Write every decision in `docs/decisions.md` (D-36).

## Proposed split (role mapping was open in D-1; swap names if the team prefers)

| Person | Part | Main deliverable |
|---|---|---|
| **Parth** | reader and data sections, code freeze and release hygiene | `docs/REPORT.md` sections 2 and 3, the fresh-clone test, the final pull requests |
| **Manya** | labelling, trends and retrieval sections | report sections on labelling and retrieval |
| **Mehak** | graph, assistant and demo flow | report section on the graph and assistant, `scripts/demo.py`, `docs/DEMO.md` |
| **Riddhi** | predictor and evaluation sections, the numbers-to-sources table, the limitations | report sections on the predictor and assistant evaluation, `docs/KNOWN_LIMITATIONS.md` update |

---

## Phase 7A - Freeze, inventory and a fresh-clone check (Day 1-2)

- [ ] Agree the freeze: after the freeze date only bug fixes and docs. Write the date in D-36. Confirm the **submission date and what must be handed in** (report, slides, demo, viva) with Parth or the instructor, and write it in D-36. This is currently unknown. **Open: the freeze date, the submission date and the hand-in format are unknown to the author and must be given by Parth or the instructor, then written in D-36.**
- [x] **Inventory:** one table in `docs/REPORT.md` (or D-36) listing every deliverable: code module, script, results file, decision ID, test file, per phase 0 to 6. Mark each as built, partly built or not built. **Done as a table in D-36.**
- [x] **Fresh-clone test** (on a different machine or a new folder): clone `main`, create a clean environment, `pip install -r requirements.txt`, put the shared data files in place, run `python -m pytest -q`, then run the demo. Write down every step that failed or was missing (a package missing from `requirements.txt`, a path, a Python version). **Done on one Windows machine, new folder and new venv; not a different machine (D-36).**
  Known traps: `sentence-transformers` and `faiss-cpu` for Phase 5, the Python and pandas version, the data files that live on Drive (`asrs_clean.csv`, weather, BTS, labels, predictions, the index), and the machine-dependent gradient-boosting results (D-26: quote the pinned predictions file).
- [x] Fix `requirements.txt`, `README.md` quick start and `docs/data_download_guide.md` from what the fresh-clone test found. **matplotlib added; the README quick start and data guide updated.**
- [x] `git status` clean on `main`, no CSV or index in git, no key or `.env` committed (search the history for `sk-`, `.env`, API-key patterns). **History searched, nothing found; the working tree is clean after the push.**

Done when: someone who did not write the code can install, run the tests and run the demo from the README alone, and the freeze, submission date and hand-in format are written down.

## Phase 7B - The end-to-end demo flow (Day 2-5)

Files: `scripts/demo.py`, `docs/DEMO.md`, an optional `docs/demo/` folder with a saved transcript.

- [x] Design one flow that shows the whole system in about ten minutes and uses only real data and pre-built artifacts: **report -> labels -> graph -> forecast -> assistant**.
  Suggested order: (1) one real report and the labels the reader gives it, next to the human codes; (2) a graph question with the A* path and its supporting ACNs; (3) a forecast row shown **with its base rate** and the standing caveat;
  (4) the assistant answering a report question with ACN citations; (5) a **refusal** (no evidence); (6) a causal question answered as an association; (7) the citation check showing a supported and an unsupported citation; (8) the negative result in one slide or screen (B vs A+).
- [x] `scripts/demo.py` runs the flow step by step, pausing between steps, with a `--auto` mode for a recording. It must work **offline** and with no paid or subscription call.
- [x] **Pre-built artifacts and where they live:** the retrieval index, the graph JSON, the predictions file and the cleaned data are gitignored. Document the exact commands to build each (`build_index.py`, `build_graph.py`, the pinned predictions zip) and how long each takes, and test that the demo fails with a clear message when one is missing, not with a traceback.
- [x] **Fallback:** save one full run's output (text and, if useful, screenshots) in `docs/demo/` so the demo can be shown if the laptop, the files or the index fail. **docs/demo/transcript.txt, text only, no screenshots.**
- [x] If the Phase 6 planner was built, add it as an optional last step; if it was cut, do not mention it as built.
- [x] `docs/DEMO.md`: the script (what to type, what to say, what the audience should notice), the expected output, and what to do if each step fails.
- [x] Tests for any new function in `src/` (the demo script itself can be thin).

Done when: `python scripts/demo.py` runs end to end on a clean checkout with the artifacts in place, the fallback transcript exists, and `docs/DEMO.md` is written.

## Phase 7C - Methodology and results write-up (Day 3-9)

File: `docs/REPORT.md` (the single write-up; sections owned as in the table). Reuse `docs/results/*.md` and the decisions; do not re-run anything just to write.

- [ ] **Outline** (agree it on day 3): 1 problem and question; 2 data (ASRS, NOAA, BTS, the 19.4% resolved-airport limit); 3 the reader (TF-IDF vs rules vs LLM vs DistilBERT, the F1 table, the human ceiling note); 4 the knowledge graph and A* (association only); **Open: the outline in docs/REPORT.md follows the plan's outline but was not agreed with the team.**
  5 the predictor (A, A+, A++, B, the leakage rules, the backtest, the negative result); 6 supporting modules (autoencoder, robustness audit); 7 the assistant (retrieval, templates, refusal, the citation check, results); 8 the planner (only if built); 9 responsible AI and honest failure cases;
  10 limitations; 11 future work; 12 the zero-expense rule and the decisions log.
- [x] **The zero-expense rule and the LLM story** (required by the roadmap): the project spent no money, no API credits and no subscription usage (D-15); the LLM was evaluated once on the 200-report dev set (600 runs) and a free TF-IDF classifier beat it on ASRS's own codes (D-14), so bulk labelling, the graph, Model B's signal and the assistant use free models.
  State plainly that the LLM was not run on the 500-report eval set or at scale.
- [x] **Honest failure cases section:** list what did not work or is weak, each with its source: B does not beat A+ (D-23, D-25), the Other-variant cell against B (D-24), weak forecasts near the base rate, hgb not reproducible across machines (D-26), the autoencoder adds nothing, the graph is dense (D-28), classifier noise (micro F1 about 0.69 and 0.50), the assistant's failed test questions (from `phase5_assistant.md`), anything cut.
- [x] **Novelty wording** exactly as the rule says ("we found no ..."), with the prior art named above.
- [x] **Every number gets a source** as it is written: the results file and table, or the command. Keep a running list `docs/NUMBERS.md` (number, where it appears, source file or command) for Phase 8 to audit. **docs/NUMBERS.md, checked by tests/test_phase7_numbers.py.**
- [x] Figures and tables: reuse the existing ones (`docs/results/figures/`); label axes, state the base rate beside forecast metrics, and show intervals. **Done: the two Phase 2 plots are embedded in section 2 of docs/REPORT.md with axes labelled; forecast tables show intervals and base rates.**
- [ ] Each section owner writes a first draft (day 3 to 7), a different person reviews it for claims that are not backed by a source (day 7 to 9). **Open: one author drafted all sections; no second person has reviewed any section.**

Done when: `docs/REPORT.md` is complete, each number has a source in `docs/NUMBERS.md`, and each section has been read by someone who did not write it.

## Phase 7D - Limitations, decisions and consistency (Day 6-9)

- [x] **Update `docs/KNOWN_LIMITATIONS.md`** (it covers Phases 0 to 4): add the Phase 3 limits (109 test positives, 62 at k_sd 1.5, one weather station per region, Alaskan and Other dropped, shares noisy), the Phase 5 limits (the question-set size, the checker's trust from the hand-check, the 19.4% region subset, filing lag), and the planner's if built.
- [x] **Decisions log audit:** every decision referenced in the report exists (D-1 to D-36), IDs are not duplicated, superseded numbers are marked (the old "118 positives", the 765 vs 762 graph edges). Note any decision still marked PROPOSED and settle it or say it stayed a proposal.
- [x] **Consistency pass over the shared docs:** `README.md` status table (it still says Phase 0 complete and Phase 1 in progress), `docs/ROADMAP.md` statuses, `CLAUDE.md` "Current phase", `docs/PROJECT.md` (the brief still describes the original LLM plan: add a banner pointing to the zero-expense update, and mark which parts were built).
- [x] Check that the layout section of `CLAUDE.md` lists the new modules (`forecasting/`, `assistant/`, `planner/` if built) and scripts.

Done when: the limitations file, the decisions log and the shared docs agree with each other and with the code.

## Phase 7E - Review, last fixes and push (Day 9-12)

- [ ] **Cross-review:** each person reads another person's report sections and runs another person's commands from the README. Log every problem in an issue list; fix or consciously defer each one. **Open: not done; needs the other three teammates.**
- [x] Re-run the full test suite on a fresh clone; run the demo once more from the fresh clone. **Tests and demo run once on one machine; a second machine is open.**
- [x] Final code and docs pushed to `main` (small commits, `git pull --rebase` first, no force-push). Decide with the team whether to tag the release (for example `v1.0`) and do it only then. **Pushed, and tagged v1.0 at Riddhi's request.**
- [x] Write **D-36**: the freeze date, the submission date and format, what was built, what was cut, and any known issue shipped on purpose. **Written, with the open items listed.**
- [ ] Tell the team the freeze has started, and hand over to Phase 8. **Open: no freeze date is set yet.**

Done when: `main` is final for code and docs, the tests pass on a fresh clone, D-36 is written, and the issue list has no open blocker.

---

## Order of work

| Day | Work |
|---|---|
| 1-2 | 7A freeze, inventory, fresh-clone test, hand-in format confirmed |
| 2-5 | 7B demo flow and artifacts |
| 3 | 7C outline agreed |
| 3-9 | 7C section drafts and reviews; `NUMBERS.md` grows as numbers are written |
| 6-9 | 7D limitations, decisions and consistency pass |
| 9-12 | 7E cross-review, fresh-clone re-run, final push, D-36 |

## Handoffs that can block someone

- Phase 5 must be finished (assistant works, test questions scored, write-up in `docs/results/`) before the demo and the assistant section can be final.
- Every owner's results file must be final before their report section is written; otherwise numbers change after they are quoted.
- The artifacts (index, graph, predictions) must be reproducible before the fresh-clone test is meaningful.

## Risks to watch

- **Numbers that move.** The gradient-boosting results differ across machines (D-26), and re-running anything can change a number already quoted. Quote from the pinned files and write the source beside each number.
- **Over-claiming in the write-up.** Keep "we found no detectable gain", never "no signal". Keep "association", never "causes". Do not describe the planner or the forecast as validated.
- **A demo that only works on one laptop.** Test it on a second machine, offline, from a fresh clone. Keep the saved transcript.
- **Stale shared docs.** Several (README, PROJECT, ROADMAP) are out of date today; fix them once, in 7D, not piecemeal.
- **Unknown hand-in format.** If the submission needs slides or a viva, that changes the write-up shape. Settle it on day 1.
- **Writing last.** Section drafts start on day 3, not after the code is done.
