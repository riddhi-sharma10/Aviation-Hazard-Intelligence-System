# Phase 6 work plan: the CSP investigation planner (stretch)

Source: `docs/ROADMAP.md` Phase 6 ("CSP investigation planner, only if Phases 1-5 are solid. Plain code, no cost.") and `docs/PROJECT.md` ("Stretch ... cut first if time is short").
This phase is **optional and is the first thing cut** (ROADMAP cut order). It is a classical-AI module (constraint satisfaction, search), so it fits the course content, but nothing else depends on it.
Written 2026-11-14, before Phase 5 is finished. Decision ID: **D-35** (D-29 to D-34 were used by Phase 5; Phase 7 will use D-36 and Phase 8 D-37).

## Decision gate (do this first, 6A)

Start Phase 6 **only if all of these are true**; otherwise write one paragraph in `docs/decisions.md` saying it was cut, and move it to `docs/FUTURE_WORK.md` (Phase 8). Cutting it is a valid, honest outcome.
- Phase 5 is finished: the assistant works for all three question types, the test questions were scored once, the write-up is in `docs/results/`.
- `python -m pytest -q` passes on `main` and Phase 7 can still start on time (see "Order of work").
- A time-box of about one week is agreed. If 6C is not working by day 4, stop and cut.

## Rules (from `CLAUDE.md`, D-15 and the earlier phases)

- **Zero cost, no LLM calls.** Plain Python only; hand-write the solver (as we did for BFS, Dijkstra and A*), do not wrap a library.
- **No claim that the planner helps real investigators.** We have no ground truth for "the right investigation". The planner is a demonstration of constraint solving on our data, and the write-up says so.
- **No ranking of series as strongest or weakest, and no forecast shown without its base rate** (`docs/results/phase3_forecast.md`). The priority score must not be a forecast ranking (see risks).
- **Every item the planner picks carries its evidence**: report ACNs and, where used, a graph path with the association note. A graph path is an association, never "causes".
- Use only months that are complete: the latest months are still being filed (filing lag, D-8), so candidate months stop at t-7.
- **Constraint limits are illustrative parameters, not real organisation data.** They live in `configs/project.yaml` under a new `planner:` section (add it at the bottom), never in code.
- Never report numbers from synthetic data. Random instances are for testing the solver only.
- No CSV or output file goes into git. A test with every new function in `src/`. `python -m pytest -q` must pass before every push. Write every decision in `docs/decisions.md` (D-35 and up).

## Proposed split (role mapping was open in D-1; swap names if the team prefers)

| Person | Part | Main deliverable |
|---|---|---|
| **Mehak** (knowledge and classical AI, she owns the graph and A*) | the CSP model and the solver | `src/ahis/planner/model.py`, `solver.py`, the search comparison |
| **Manya** (owns labels and trend tables) | candidate list and priority score inputs | `src/ahis/planner/candidates.py`, `scoring.py` |
| **Riddhi** (owns the evaluation habit) | correctness checks, sensitivity, write-up | `tests/test_planner.py`, `docs/results/phase6_planner.md` |
| **Parth** | go/no-go gate, review, plan CLI | the gate decision, `scripts/plan_investigations.py` |

---

## Phase 6A - Gate and scope (Day 1)

- [x] Hold the go/no-go check above and write it in `docs/decisions.md` as **D-35** (go, or cut with the reason). **Done 2026-11-15: GO, time-boxed** (gate evidence in D-35: Phase 5 finished, 343 tests pass, main in sync).
- [x] Fix the scope in one paragraph: what an "investigation item" is, what the planner returns, and what it will **not** claim. (Written in D-35.)
- [x] Agree owners, the time-box and the stop rule. **Superseded: Riddhi did all of Phase 6 herself in one session (D-35); the stop rule was not triggered.**

Done when: D-35 is written and everyone has seen it. (D-35 is written; no team input was needed because one person did the whole phase.)

## Phase 6B - Define the problem (Day 1-2)

Write the model in plain words before any code, in D-35 or `docs/results/phase6_planner.md`.

- [x] **Candidates (the variables' values):** one item per (FAA region, hazard category, complete month), taken from the 16 viable series (D-19) so we reuse data we already trust. Each item has its report count, how far it is above its own 12-month baseline
  (the same rule as the target, D-4, but on a past month, so it is not a forecast), its supporting ACNs and, optionally, one graph path to a hazard node.
- [x] **Decision:** choose up to K items to investigate this month (a slot for each). This is a constraint satisfaction problem with an objective, so a **constraint optimisation problem**: find the assignment that satisfies every constraint and has the best total score.
- [x] **Constraints (illustrative limits, in config):**
  1. at most K items in total (capacity);
  2. at most m items per region (one team per region);
  3. at most n items per hazard category (diversity);
  4. an item needs at least s supporting reports in its window (minimum evidence);
  5. only complete months (month at most t-7);
  6. no two items from the same series (so one series cannot fill the plan on its own).
- [x] **Objective:** maximise the sum of item scores. The score is defined in 6C.
- [x] Write the assumptions list: the limits are made up, the score is a rule and not a measure of risk, and the planner is not validated.

Done when: the problem is written down in plain words with every constraint and the objective. **Drafted in D-35 (2026-11-15) with illustrative defaults K = 5, m = 2, n = 2, s = 3, window of 3 complete months; a feasibility check on the real dataset is there too (about 47 candidates per planning month, 4 elevated per month). The team is asked to confirm or change the numbers before 6C.**

## Phase 6C - Candidates and the priority score (Day 2-3)

Files: `src/ahis/planner/candidates.py`, `src/ahis/planner/scoring.py`, `tests/test_planner_candidates.py`.

- [x] Build the candidate table from `asrs_clean.csv` (counts, same region mapping and viable series as the forecast) and `labels_long.csv` (predicted labels) for a chosen month. Keep the supporting ACNs per item.
- [x] **Score = a transparent weighted sum**, weights in config: (a) excess over the series' own baseline, in standard deviations (past data only); (b) the share of the month's reports that carry the most frequent hazard-linked label; (c) optional: the strength of one graph path (`cond_prob`, `n_acns`), with the association note.
  **Forecast probability is not an input by default.** If the team wants it, it enters with a capped weight, is switched off by default, and is always shown next to its base rate.
- [x] Never use `eval_acns.txt`. Never use the synopsis. Keep every score component visible in the output so nobody has to trust one number.
- [x] Tests (hand-made table): the score is monotone in each component; a month later than t-7 is rejected; an item with too few reports is dropped; supporting ACNs are carried through.

Done when: `candidates(month)` returns a table with score components and ACNs, and tests pass.

## Phase 6D - Hand-written solver (Day 3-4)

Files: `src/ahis/planner/model.py`, `src/ahis/planner/solver.py`, `tests/test_planner_solver.py`.

- [x] `model.py`: the problem (items, constraints, objective) and a `check(plan)` function that verifies every constraint and returns the list of violations. Every plan the planner outputs must pass `check`.
- [x] `solver.py`, three solvers on the same model:
  1. **greedy** (best score first, skip if a constraint breaks), the baseline;
  2. **backtracking** with constraint checks at each assignment;
  3. **backtracking with forward checking and a good variable order** (most constrained first), plus a score bound to cut branches that cannot beat the best plan so far (branch and bound).
- [x] Count nodes visited and runtime for each, so we can show the same kind of table as for A* vs Dijkstra.
- [x] Tests: a tiny hand-made instance with a known best plan; all three solvers return plans that pass `check`; the two backtracking solvers return the same best score as exhaustive search on small random instances (up to about 15 candidates); greedy is never better than the optimum; an impossible instance (for example `s` larger than any item has) returns "no plan" and not a bad plan; capacity, region and category limits are each enforced.

Done when: all three solvers run, plans always pass `check`, the optimum matches brute force on small instances, and tests pass.

## Phase 6E - Evaluation and sensitivity (Day 4-5)

- [x] **Solver comparison table** on real candidate sets (several months): score, nodes visited, runtime for greedy, backtracking and backtracking with forward checking. Report plainly where greedy is already optimal.
- [x] **Sensitivity:** how much does the chosen plan change when the limits (K, m, n, s) or the weights move by a little? Report the share of items that stay in the plan. If small changes reshuffle the plan, say the plan is fragile.
- [x] **No claim of usefulness.** There is no ground truth for the right investigation, so do not compute an accuracy. A possible sanity check, stated as only a sanity check: how many chosen items were in a series that was *actually* elevated in the following complete month (hindsight, small n, not evidence of value).
- [x] Bootstrap intervals only where there is something to resample (for example over months); do not invent statistics for a single plan.

Done when: the comparison and sensitivity tables exist, with the limits stated.

## Phase 6F - Command line, write-up and decision (Day 5-6)

- [x] `scripts/plan_investigations.py --month YYYY-MM`: prints the chosen items with score components, supporting ACNs and the standing note ("illustrative limits, not validated, priority is a scoring rule and not a risk ranking"). The assistant integration is optional and the first part of this phase to cut.
- [x] `docs/results/phase6_planner.md`: the model, the assumptions, the comparison table, the sensitivity table, an example plan, the failure cases and the limits. Report negative results as plainly as positive ones.
- [x] Close **D-35** with the result, and update `docs/ROADMAP.md` (Phase 6 status), `README.md` and `CLAUDE.md`. If the phase was cut, say so there and put it in `docs/FUTURE_WORK.md`.
- [x] `python -m pytest -q` (passes), then push (`git pull --rebase` first).

Done when: the CLI works for a real month, the write-up is in `docs/results/`, D-35 is closed, and tests pass.

---

## Order of work (planned 5 working days; done in one session, 2026-11-15)

| Day | Work |
|---|---|
| 1 | 6A gate (done), 6B problem definition (drafted); team confirms owners and the numbers |
| 2 | 6C candidates and the priority score |
| 3 | 6D solvers and `check`; **stop rule: if the solver does not work by the end of today, cut the phase** |
| 4 | 6E comparison and sensitivity |
| 5 | 6F command line, write-up, D-35 closed |

## Risks

- **It can look like a risk ranking.** The planner orders items by a score. Say clearly that this is a rule under stated assumptions, not proof one series is riskier, and keep the forecast out of the score by default (the Phase 3 write-up forbids ranking series by forecast).
- **Made-up constraints.** The limits are illustrative. Do not describe them as real investigator capacity.
- **No ground truth.** Do not report an accuracy. A solver that matches brute force proves the solver is right, not that the plan is useful.
- **Time.** It is the stretch goal. If Phase 5 slips or Phase 7 is at risk, cut it without guilt: record it as future work.
- **Reuse, not new data.** Everything comes from files we already have. If a candidate needs data we do not have, drop that component.
