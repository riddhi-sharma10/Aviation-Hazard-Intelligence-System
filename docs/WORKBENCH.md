# AHIS Workbench: the system a client uses

Written for the team and for anyone who runs the system. It replaces the results-viewing dashboard (D-40, D-44), which it does not use (D-45). Everything runs on one machine: no LLM, no paid service, no network once the model weights are cached (D-15).

## Who it is for and what they can do

A safety analyst at an airline, airport or regulator, who has reports and wants to read them faster, see what they have in common with past reports, watch the counts over time and decide what to look at first. Each screen is one job.

| Screen | The job | What it uses |
|---|---|---|
| **Desk** | See what the monitor flags for the latest complete month; start an analysis or a question | monitor, report store |
| **Analyse a report** | Paste a narrative. Get the reader's labels on four axes, the sentence behind each, similar past reports, the factors that appear with the labels, and a stability check (reworded, swapped names, typos) | saved reader, embeddings, factor graph |
| **Assistant** | Ask in plain words (reports, how two factors link, a stored forecast). Follow-ups work ("what about the Eastern region?"). Every answer has evidence cards and a citation check against the analysts' codes; it declines what it cannot support | the Phase 5 assistant, report store |
| **Factor graph** | Find the association path between two labels (A*), see the reports behind each step, compare BFS, Dijkstra and A*, explore what goes with a label | the Phase 2 graph |
| **Monitor** | Monthly reports per region and hazard category against each series' own limit (mean + 1 SD of the previous 12 months); months still filling are marked; backtest forecasts beside the base rate; weather and traffic context; expert-rule and autoencoder baselines | the Phase 3 and 4 results |
| **Prioritise** | Build a plan of series-months to look at first, within limits the user sets (items, per region, per category, minimum reports, window, weight); see the three solvers on the same problem | the Phase 6 planner |
| **Your data** | Upload a CSV of the client's own reports. The reader labels every narrative; get monthly counts with flagged months, the factor mix, hazard categories, a searchable table and a labelled CSV to download | saved reader |
| **Saved cases** | Reopen, annotate and export (printable HTML briefing) any analysis, plan, series or conversation | local state file |
| **Evidence and method** | The forecast comparison computed from the pinned predictions (A, A+, A++, B with intervals), the reader tables, the limitations, and the project documents as written | results files, `docs/` |

The audit's 15 features are all reachable: report analysis, factor extraction, evidence quotes (verification), the knowledge graph, A*, trends, weather and traffic context, forecasts, the autoencoder score and the expert-rule baseline (in the Monitor), the planner, the assistant with citations, the robustness check (stability), and the bias and prompt-experiment documents. The assistant is still template-based with no LLM (D-42).

## Run it

```
pip install -r requirements.txt
python scripts/build_workbench.py        # once per machine: report store, series table, saved reader (about 6 minutes)
python scripts/run_workbench.py          # opens http://127.0.0.1:8765
```

The interface opens at once; each part loads in the background and switches its screens on when ready (about 35 seconds for everything on the author's machine; the first start also computes the forecast comparison, about a minute, then caches it). **System status** shows each part and the fix if one is missing. `--host 0.0.0.0` exposes it to the network; there is no sign-in, so use it only on a network you trust.

Needs the shared files named in `docs/DEMO.md` (cleaned ASRS table, retrieval index, graph, labels, pinned predictions) and the cached MiniLM weights.

## How it is built

- `src/ahis/workbench/` holds the tested logic: `reader_model` (the saved reader), `store` (SQLite report store), `analyze`, `monitor`, `chat`, `graph_service`, `planner_service`, `uploads`, `state_store` (cases and conversations), `export`, `evidence_service`, `runtime` (background loading and status), `api` (FastAPI routes).
- `workbench/web/` is the interface: plain ES modules, hand-written SVG charts, bundled IBM Plex fonts. No build step, no framework, nothing loaded from the network. Light and dark themes.
- **The saved reader** is the TF-IDF + logistic regression of D-16, fitted once on the train split (up to 2022-12) with thresholds tuned on the validation months. It is the model that labels the validation and test reports in the corpus, so its held-out scores are the Phase 1 numbers. It labels a narrative in about 0.07 s.
- Anything built from ASRS keeps the rules of `CLAUDE.md`: the reader sees the narrative only; forecasts are shown only with their base rate and the caveat, from the control models (never Model B); lists of regions and series are alphabetical, never ranked; paths are associations.
- User files stay under `data/workbench/` (gitignored): `state.db` (cases, conversations) and `uploads/`. The rebuilt files are under `data/processed/workbench/`.

## What it does not do

- It does not make the forecasts better. They are only slightly above the base rate and the Monitor says so (D-25).
- Labels are a classifier's reading: about 0.69 micro F1 on contributing factors and 0.53 on human factors against analysts' codes that are noisy. On a client's own reports, which are not ASRS reports, they will be less reliable; the Your data screen says so.
- The planner's limits and score are illustrative. Custom limits make it usable, not validated (D-35).
- Nothing is generated: the assistant fills fixed templates with retrieved evidence, so it can be stiff and it only handles the phrasings its router knows (docs/results/phase5_assistant.md).
- The weather in the Monitor is one station per region.
- No sign-in, one user, one machine. No deployment.

## Tests

`tests/test_workbench_core.py`, `_services.py`, `_api.py` (synthetic data only, never reported). They cover the store, saved state, export escaping, upload parsing and flags, the monitor's filing-lag marking and control-only forecasts, graph search, analysis, chat follow-ups and citation checks, every API route including a part that is not ready, and a Node syntax check of every interface file. They do not click through the interface; that was done by hand in a browser on the author's machine.

## Not done

A second person trying each screen; a run on a second machine; screenshots in the documents; a browser test of the interface in code; the human rehearsal of any demo of it.
