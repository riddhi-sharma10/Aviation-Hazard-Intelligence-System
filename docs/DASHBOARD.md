# AHIS dashboard: pages, rules and color theme

Plan for the web interface. Status: **rebuilt as nine pages on 2026-11-17 (D-44); the page list is in `docs/DASHBOARD_FINAL_SPEC.md`, this file keeps the colour theme and design rules.** Run it with `streamlit run app/Home.py`. Stack: Streamlit + Plotly, local only and offline (D-15: no cost, no LLM calls).
The app reads the artifacts the demo already uses (see `docs/DEMO.md`) and calls `ahis.assistant.compose.answer()` for the assistant.
Pages go in `app/pages/*.py`. Logic goes in `src/ahis/dashboard/` with a test for each function. Launch with `streamlit run app/Home.py`.

## Design rules (from CLAUDE.md and the phase docs)

- Every forecast is shown next to its base rate. Alaskan and Other show a refusal (D-19), not a number.
- No "strongest" or "weakest" series ranking. Show pooled results, or one series at a time with its positive count.
- Graph paths say "associated with", never "causes". A banner on the graph page says association only.
- The B vs A+ negative result is on the Home page, not buried.
- Real data only. No synthetic data, no ACNs starting with 9.
- A missing artifact gives a clear message naming the file and the command that builds it, not a traceback (as in `scripts/demo.py`).
- Forecast numbers come from the pinned predictions file, never a regenerated one (D-26).

## Pages (8)

| # | Page | What it shows | Data source |
|---|---|---|---|
| 1 | **Home** | The question, the three layers (Reader, Predictor, Assistant), the headline result (B does not beat A+, every interval includes 0), phase status | `phase3_forecast.md` |
| 2 | **Reports and Reader** | Pick or search an ACN, read the narrative, compare the reader's out-of-fold labels with the analysts' codes. F1 table (micro, macro, per-class) with bootstrap CIs and the ceiling caveat | `asrs_clean.csv`, `labels_long.csv`, `phase1_f1_table.md` |
| 3 | **Trends** | Region x category x month charts with filters. Note: only 19.4% of reports have a resolved airport | `region_month_shares.csv`, `phase2_trends.md` |
| 4 | **Knowledge Graph** | Node-link view of the 49 labels (top-k edges by default, the graph is dense, D-28). A* path finder between two labels with supporting ACNs. A* vs Dijkstra vs BFS on nodes expanded | `ahis_graph.json`, `phase2_search_comparison.md` |
| 5 | **Forecast** | Pick a region and category. Probability from A, A+, A++ and B against the base rate. Pooled results table with CIs, paired B vs A+ difference plot, sensitivity runs | `predictions.csv` (pinned), `phase4_paired_tests.md`, `phase5_sensitivity.md` |
| 6 | **Assistant** | Chat box calling `answer()`. Cited ACNs as expandable report cards, graph paths drawn, refusals with reason codes, citation-check badges. A known-failures panel | `data/processed/assistant/`, `phase5_assistant.md` |
| 7 | **Evaluation and Robustness** | Assistant scores (27 of 30 correct decisions, report citations 100%, graph citations 72%), robustness flip rate, autoencoder ablation (adds nothing) | `phase4_*.md`, `phase5_assistant.md` |
| 8 | **Planner** (optional) | Constraint planner with adjustable region and category limits, greedy vs exact. Banner: limits are illustrative, not a risk ranking | `phase6_planner.md` |

There is no docs page. The report, roadmap and decisions log stay in the repo. Caveats sit on the page where they apply:
Forecast (base rate, "only slightly above chance", 109 positives), Graph (association only), Planner (illustrative limits).

## Build order

1. First cut: Home (1), Forecast (5), Assistant (6). They carry the main result and the working system.
2. Then Reports and Reader (2), Knowledge Graph (4), Trends (3), Evaluation (7).
3. Planner (8) last. Cut order if time is short: Planner, then Trends, then the interactive graph (a static plot will do).
   Never cut Forecast with its base rate, or the Assistant.

## Build notes

- The retrieval index is the slow part (about 70 s in the demo). Cache it with `st.cache_resource`, show a spinner, set `HF_HUB_OFFLINE=1`.
  The MiniLM weights must be downloaded once beforehand.
- `data/` is gitignored, so the app only runs where the artifacts are in place. Do not commit data, indexes or keys.
- Write the decision in `docs/decisions.md` (D-40) and add a Dashboard section to the README.

## Color theme: "night ops"

Dark by default, with a light option. Deep navy for the cockpit-display feel. Amber is reserved for caution, as on a cockpit panel,
so a warning always looks like a warning. The model colors keep **B visually distinct** because it is the model under test.

### Dark (default)

| Role | Hex | Use |
|---|---|---|
| Background | `#0B1626` | page |
| Surface | `#12233A` | cards, sidebar |
| Border | `#223754` | dividers, card edges |
| Text | `#E6EDF5` | body |
| Muted text | `#8FA3BA` | captions, axis labels |
| Primary | `#38BDF8` | links, buttons, selected state |
| Caution | `#F5A524` | caveat banners, "association only", "illustrative" |
| Good | `#34D399` | supported citation, check passed |
| Bad | `#F87171` | refusal reason, unsupported citation, failure |

### Light (optional)

| Role | Hex |
|---|---|
| Background | `#F6F8FB` |
| Surface | `#FFFFFF` |
| Border | `#D5DEE9` |
| Text | `#0B1626` |
| Muted text | `#5B6B80` |
| Primary | `#0369A1` |
| Caution | `#B45309` |
| Good | `#047857` |
| Bad | `#B91C1C` |

### Chart colors (same in both themes)

| Series | Hex | Note |
|---|---|---|
| Model A | `#7C8DA6` slate | weather, traffic, season only |
| Model A+ | `#38BDF8` sky | the control that matters |
| Model A++ | `#A78BFA` violet | human-coded shares control |
| Model B | `#E879F9` magenta | text signal, the model under test |
| Base rate | `#E6EDF5` dashed line (dark) / `#0B1626` (light) | always drawn on forecast charts |
| Confidence band | series color at 20% opacity | intervals |

Rules: amber means "read this caveat" and is never used for a model. Green and red are only for check results, never for "better" or "worse"
forecasts (the differences are not significant). Do not rely on color alone: label lines directly and use different line styles as well.

### Streamlit config (`.streamlit/config.toml`, dark default)

```toml
[theme]
base = "dark"
backgroundColor = "#0B1626"
secondaryBackgroundColor = "#12233A"
textColor = "#E6EDF5"
primaryColor = "#38BDF8"
font = "sans serif"
```
