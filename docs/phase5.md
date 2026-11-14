# Phase 5 work plan: the Assistant (three people, in parallel)

Phases 0 to 4 are done (Phase 4, the autoencoder ablation and robustness audit, was finished by Parth on 2026-11-09, D-26). Phase 5 builds a grounded
assistant over what we already produced: the labelled reports, the knowledge graph and the forecast results. Source: `docs/ROADMAP.md` Phase 5.

Rules for everyone (from `CLAUDE.md` and D-15):
- **Zero cost, no LLM calls.** Free local embeddings, templated answers. An Ollama paraphrase layer is optional and is the first thing cut.
- **Every claim carries a citation**: report ACNs, an A* path, or a forecast row. No evidence means the assistant says so and refuses.
- **Wording:** a graph path shows association, never "causal". Forecasts are weak (every model is near the 0.239 base rate), so a forecast is
  always shown next to its base rate, and series are never ranked as strongest or weakest (`docs/results/phase3_forecast.md`).
- **Index narratives only**, never the synopsis (it leaks the codes). The ACN is metadata, never embedded.
- **Never tune on `configs/eval_sets/eval_acns.txt`.** Tune thresholds on dev questions, then freeze them before scoring the test questions.
- **Never report numbers from synthetic data.** Synthetic or stub files are for testing code only.
- No CSV, index or embedding file goes into git (`data/` is gitignored). Share big files over Drive, as before.
- Write every decision in `docs/decisions.md`. D-26 to D-28 are already used (Parth, Phase 4 and graph clean-up), so IDs are reserved from D-29 so we do not collide: **D-29 Manya, D-30 Mehak, D-31 Riddhi**.
- Add a test with every new function in `src/`. `python -m pytest -q` must pass before every push.
- Work in small commits straight to `main`; run `git pull --rebase` before each push. Each person mostly adds new files, so merges should not conflict.

| Person | Workstream | Main deliverable |
|---|---|---|
| **Manya** | Retrieval, index and the refusal rule | `src/ahis/assistant/retrieval.py`, the cached index, retrieval check |
| **Mehak** | Graph evidence, question router and answer builder | `graph_evidence.py`, `router.py`, `compose.py`, `scripts/ask.py` |
| **Riddhi** | Forecast evidence, citation checker, evaluation and write-up | `forecast_evidence.py`, `verify.py`, `scripts/eval_assistant.py`, `docs/results/phase5_assistant.md` |

Role-to-person mapping was open in D-1; this table is a proposal. Swap names if the team prefers, the interfaces below do not change.

---

## The shared contract (agree on day 1, before anyone writes logic)

Mehak pushes `src/ahis/assistant/types.py` on day 1 (about an hour of work, no logic) so all three code against the same shapes. Proposed:

```python
@dataclass
class Evidence:
    kind: str              # "report" | "graph_path" | "forecast"
    claim: str             # the short statement this evidence supports
    acns: list[str]        # cited reports; empty for a forecast
    payload: dict          # kind-specific details (path steps, probabilities, ...)
    score: float           # retrieval similarity, or 1.0 where it does not apply

@dataclass
class Answer:
    text: str              # the templated answer
    citations: list[Evidence]
    refused: bool
    reason: str            # why it refused, empty otherwise
```

Each person exposes one function that returns `Evidence` objects, and Mehak's answer builder is the only place that turns them into text:

| Owner | Function | Returns |
|---|---|---|
| Manya | `retrieval.search(query, k=10, region=None, months=None, label=None)` | list of report hits as `Evidence(kind="report")` |
| Manya | `retrieval.enough_evidence(hits)` | `bool` plus a reason string (the refusal rule) |
| Mehak | `graph_evidence.link(source, target)` | `Evidence(kind="graph_path")` or `None` if no path |
| Riddhi | `forecast_evidence.lookup(region, category, month)` | `Evidence(kind="forecast")` or `None` if outside the backtest |
| Riddhi | `forecast_evidence.explain_none(region, category, month)` | the reason string for a `None` (so the assistant says why) |
| Riddhi | `verify.check(evidence)` | per-citation verdict: supported / not supported / cannot tell |

Mehak also keeps a tiny `tests/` fixture with hand-made `Evidence` objects so Manya and Riddhi can test against it before the real pieces exist.

---

## Manya: retrieval, index and the refusal rule (decision D-29)

You own the labelled corpus, so you build the search over it.

1. **Choose the embedding model** (a small `sentence-transformers` model such as MiniLM; check the size and CPU speed) and record the choice and why in D-29.
   `sentence-transformers` and `faiss` already import on our machines; add `sentence-transformers` and `faiss-cpu` to `requirements.txt`. The model weights download
   once from Hugging Face (free), so do that first run with internet.
2. **Build the index:** `scripts/build_index.py` reads `narrative` and `acn` from `data/interim/asrs_clean.csv`, embeds all usable reports once (expect a long CPU run, so make
   it resumable and cache to `data/processed/assistant/`), and saves the vectors plus a metadata table (`acn, month, region, split`, the human codes and the predicted labels from
   `labels_long.csv`). Gitignored; share over Drive.
3. **`src/ahis/assistant/retrieval.py`:** `search()` with optional filters (region, month range, a label or hazard category). Return the ACN, score, a short snippet, and both the human
   codes and predicted labels, so Riddhi's checker can use them. A filter that matches nothing returns an empty list, not an error.
4. **Refusal rule:** `enough_evidence()` says no when there are too few hits, or the best score is below a threshold. Choose the thresholds on the dev questions only (see Riddhi's
   question set), freeze them, and write them in D-29. Put them in the `assistant:` section of `configs/project.yaml`, not in code.
5. **Retrieval check:** for queries that name a label ("fatigue", "ATC issue"), what share of the top-k reports carry that label in the **human** codes? Report it per label with a
   bootstrap interval in `docs/results/phase5_retrieval.md`. Say plainly where it is poor.
6. **Tests:** index and metadata rows line up; filters work; an empty filter returns no hits; the refusal rule triggers on a nonsense query (use a tiny hand-made corpus, never real numbers).
7. **Housekeeping on day 1:** create the `assistant:` section at the bottom of `configs/project.yaml` with one sub-key each (`retrieval`, `answers`, `evaluation`) so nobody else edits your lines.

Done when: the index builds from the real corpus, `search()` and `enough_evidence()` work, the retrieval check is written, tests pass, and Mehak and Riddhi confirm they can call it.

## Mehak: graph evidence, question router and answer builder (decision D-30)

You own the graph, and you build the part that turns a question into an answer.

1. **Day 1:** push `types.py` (above) and a few hand-made `Evidence` fixtures.
2. **Graph file:** regenerate it with `python scripts/build_graph.py` (it needs `labels_long.csv` and `asrs_clean.csv`). Keep `min_support` 20 (D-18) and the lift filter `--min-lift 1.5` (D-28, the default).
   D-28 records 765 edges; a local rebuild on 2026-11-14 (Mehak and Riddhi, independently) gives **762 edges** with the same **4 isolated labels** (Deviation / Discrepancy - Procedural,
   No Specific Anomaly Occurred, Other, Logbook Entry). Treat the 3-edge gap as machine noise and quote 762 for a local graph and 765 for D-28. A graph file left over from before
   2026-11-09 has the old 1,241-edge version with 3 isolated labels and different paths, so rebuild it rather than reusing it.
3. **`src/ahis/assistant/graph_evidence.py`:** `link(source, target)` uses `build.resolve_node`, runs `search.astar_landmarks` and `search.explain_path`, and returns the path with each step's
   `cond_prob`, `n_acns` and supporting ACNs. Unknown label names, or no path, return `None` (never a guessed path). Always attach `ASSOCIATION_NOTE`.
4. **`src/ahis/assistant/router.py`:** a rule-based router (keywords and label-name matching, no LLM) that decides which of the three question types it is: report lookup, link between
   two labels, or forecast. It must send these to a refusal, each with the matching reason code from `configs/assistant_questions/` (`refuse_reason`): a **ranking request** ("which series has
   the strongest forecast?", `ranking_request`), an **out-of-scope** question (live weather, advice, anything with no report, link or forecast intent, `out_of_scope`), a link with a **label that is not in the
   taxonomy** (`unknown_label`), a forecast for a **dropped region** (Alaskan or Other, `dropped_region`) or a month outside 2024-01 to 2026-05 (`month_out_of_range`, `future_month`), and a mixed question
   (for example forecast and link in one sentence). A link question with a valid label pair but no path is refused by `graph_evidence.link()` returning `None` (`no_path`), and a report question
   with weak retrieval is refused by Manya's `enough_evidence()` (`no_evidence`). A "does X cause Y" question is answered as an association (reframed), not refused. Write the rules down in D-30.
5. **`src/ahis/assistant/compose.py`:** `answer(question) -> Answer`. Fixed templates, one per evidence kind. Every sentence names its evidence (ACNs, path, forecast row). Calls Manya's
   `enough_evidence()` and refuses when it says no, and when the router cannot place the question. Wording rules: "associated with", never "causes"; forecasts always show the base rate.
6. **`scripts/ask.py`:** a command-line way to ask one question and print the answer and its citations. This is the basis of the Phase 7 demo.
7. **Optional, only if everything else is solid:** an Ollama paraphrase of the templated text, with a check that it adds no new ACN or number. Cut first (ROADMAP cut order).
8. **Tests:** router sends known example questions to the right type; `link()` on a tiny hand-made graph returns the known path and `None` for a missing node; every answer text contains
   a citation or is marked refused; the word "causes" never appears in a templated answer.

Done when: `python scripts/ask.py "<question>"` works for all three question types and for a refusal, and tests pass.

## Riddhi: forecast evidence, citation checker, evaluation and write-up (decision D-31)

You own the forecast results and the evaluation statistics, so you do the forecast piece and the part that measures whether the assistant is any good.

1. **Get the predictions file.** `data/processed/forecast/predictions.csv` is gitignored. The **pinned file** is the original Phase 3 run (sha256 `f61442897e760a3c77c3b55ec9e3281c8105cdeea6a436300dc390295f128d96`,
   3,656 rows), shared over Drive by Riddhi on 2026-11-14 with a README (D-31); put it at that path and check the hash. **Do not regenerate it** with `run_forecast.py --include-b`: D-26 found that
   HistGradientBoosting results are not reproducible across machines (depth 2 and 3 are within 0.001 val Brier, so another machine can pick the other one; hgb A+ PR-AUC was 0.293 on one machine and
   0.264 on another). Logistic regression reproduces exactly. The assistant reads the pinned file, so its numbers match the Phase 3 tables. The unzipped folder must not be committed.
2. **`src/ahis/assistant/forecast_evidence.py`:** `lookup(region, category, month)` returns the model's probability, the actual outcome, the base rate, and the standing caveat. Decide which
   model and group to show and record it in D-31; the A+ control (both families) is the least biased choice, since showing B alone would favour the text signal. Only the 16 series and the
   test months 2024-01 to 2026-05 exist. Anything else (Alaskan, Other, a month outside the range, a future month) returns `None` and the assistant must say why, not invent a number.
   Never rank series (see the per-series warning in `phase3_forecast.md`).
3. **Question set, written first:** about 50 questions, tagged answerable (report lookup, link, forecast) or unanswerable (no evidence, unknown label, out-of-range month, a causal
   question that must be reframed as association). Split into **dev questions** (Manya and Mehak tune thresholds and rules on these) and **test questions** (frozen, scored once). Commit
   the list to `configs/assistant_questions/` before anyone tunes anything.
4. **`src/ahis/assistant/verify.py`:** `check(evidence)` tests whether each cited ACN really supports the claim. A report cited for label X is supported if X is in that report's **human**
   ASRS codes (independent of our classifier). Graph-edge ACNs are checked the same way for both labels, which also measures classifier noise; say that in the write-up. Add a
   narrative-similarity check as a second signal, and return "cannot tell" instead of guessing when the codes are missing.
5. **`scripts/eval_assistant.py`:** runs the test questions through Mehak's `answer()` and reports, with bootstrap intervals: citation precision (share of citations supported), refusal
   accuracy on unanswerable versus answerable questions, and how many answers were wrongly refused. Use the existing helpers in `ahis.eval.metrics`.
6. **Hand-check a sample:** read about 30 citations yourself and compare with the automatic verdicts, so we know how far `verify.py` can be trusted.
7. **Write-up:** `docs/results/phase5_assistant.md` with the tables, the failure cases listed plainly, and the limits (19.4% of reports have a resolved airport, filing lag, noisy
   classifier labels, weak forecasts). Report negative results as plainly as positive ones. Then tick Phase 5 in `ROADMAP.md`, `CLAUDE.md` and the stale status table in `README.md`.
8. **Tests:** `lookup()` returns `None` outside the 16 series and the test months; `check()` marks a citation unsupported when the label is absent from the human codes; the evaluation
   harness gives perfect scores on a hand-made all-correct set and poor ones on a deliberately wrong set (synthetic, for testing only).

Done when: the question set is committed, `eval_assistant.py` produces the results table on real data, the write-up is in `docs/results/`, and tests pass.

---

## Order of work

| Day | Manya | Mehak | Riddhi |
|---|---|---|---|
| 1 | `assistant:` config section, requirements, pick the embedding model | push `types.py` and fixtures, regenerate the graph | regenerate predictions, start the question set |
| 2 | build the index (long run, resumable) | `graph_evidence.link()` and tests | commit the question set (dev and test split) |
| 3 to 4 | `search()`, filters, `enough_evidence()` | router and templates, `compose.answer()` | `forecast_evidence.lookup()`, `verify.check()` |
| 5 | retrieval check, tune thresholds on dev questions | `scripts/ask.py`, tune router rules on dev questions | evaluation script, run on dev questions |
| 6 | freeze thresholds, write D-29 | freeze rules, write D-30 | hand-check 30 citations, write D-31 |
| 7 | help review and fix failures | optional Ollama layer if time | run the test questions once, write `phase5_assistant.md` |

Code freeze for the project is Dec 10 (`docs/PHASE2_3_PLAN.md`); Phase 5 should be finished well before that so Phase 7 integration has time.

Check in daily with a short message: what is done, what is blocked, what you need from whom.

## Handoffs that can block someone

- Mehak's `types.py` (day 1) blocks everyone's function signatures.
- Manya's index blocks the real `search()` for Mehak and the retrieval part of Riddhi's evaluation. Until it exists, use the hand-made fixtures.
- Riddhi's committed question set must exist **before** Manya and Mehak start tuning, so the dev and test questions are fixed first.

## Risks to watch

- **Circular checking:** the citation checker uses the human codes, but the graph's edge ACNs come from classifier labels. A low score there reflects classifier noise (micro F1 about
  0.69 and 0.50), not only assistant errors. Report both readings.
- **Hazard nodes in the graph are gold-derived** (D-18), while other nodes are classifier output. Say so when an answer uses them.
- **Tuning on the test questions:** thresholds are chosen on dev questions only, frozen, then the test questions are scored once.
- **Overclaiming:** the assistant must not say a label "causes" another, must not rank series, and must not present a forecast without its base rate.
- **Thin region data:** only 19.4% of reports have a resolved airport, so region questions rest on a small subset; the latest ~6 months are incomplete (filing lag, D-8).
- **Index size and run time:** embedding about 51k narratives on CPU is a long run. Make it resumable and run it early.
