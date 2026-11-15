# Data download guide

Do these by hand in a browser. Downloads are not automated, and raw data is gitignored.
Everything here is from memory of how these sites usually work. **Check each step against the live site** and fix this
file where it is wrong.

## 1. NASA ASRS reports (the main dataset)
1. Open the ASRS Database Online (search "ASRS database online" on asrs.arc.nasa.gov) and use the report search.
2. Set a date range, then pick output fields. Include at least: ACN, Date, Locale Reference, State Reference, Flight Phase,
   Anomaly, Contributing Factors / Situations, Primary Problem, Human Factors, Narrative, Synopsis.
3. The export is capped at **5,000 records per download** (confirmed against the live tool 2026-09-24 - it
   pops a dialog and refuses anything larger). Slice by date - roughly a half-year per file, since the full
   2018-2025 range returned ~42,763 ACNs (~5,300/year on average, so a half-year slice stays safely under the
   cap, but check busier periods). The loader warns when a file is exactly cap-sized.
4. Save the CSVs into `data/raw/asrs/`. Keep the original file names.
5. **First, download only about 100 rows** and run:
   ```
   python scripts/load_asrs.py --raw-dir data/raw/asrs --out data/interim/asrs_clean.csv
   ```
   Check the header layout, the `;` separator, the date format and what the airport field looks like. If the loader fails,
   fix `src/ahis/asrs/loader.py` (the `PATTERNS`) before downloading everything.
6. Then download the full range and rerun the loader. Open `data/interim/asrs_clean_value_counts.md` and use it to freeze
   `configs/taxonomy_v1.yaml`.

## 2. NOAA weather (Manya)
Options, pick one and note it in `docs/decisions.md`:
- NOAA Integrated Surface Database (ISD) or Local Climatological Data (LCD), keyed by weather station ID.
- Iowa Environmental Mesonet ASOS archive as an alternative for airport METAR data (verify it covers our airports).
Aggregate to airport-month: for example mean wind, gust max, days with low visibility, days with precipitation.
Needs the airport-to-station crosswalk (D-9).

## 3. Traffic (Manya)
- BTS On-Time Performance or T-100 aggregated to airport-month, or FAA OPSNET operations counts.
- Aggregate to airport-month operations. Check that airport codes match ASRS.

## 4. Before you trust anything
- Run the sparsity report on the real clean table: `python scripts/sparsity_report.py --clean data/interim/asrs_clean.csv`.
- A NO-GO verdict is a useful result. It tells us to reduce scope now (fewer categories, pooled airports) instead of in December.
- Do not commit raw data. Do not paste API keys into any file that is tracked.

## Rebuilding the demo artifacts (Phase 7)

The demo and the assistant read files that are not in git. Each is rebuilt by a command, or copied from the shared Drive folder. `python scripts/demo.py` lists any that are missing, with the command.

| File | Command | Time |
|---|---|---|
| `data/interim/asrs_clean.csv` | the loader in section 1 | minutes |
| `data/processed/labels/labels_long.csv`, `region_month_shares.csv` | `python scripts/label_corpus.py` | about a minute |
| `data/processed/graph/ahis_graph.json` | `python scripts/build_graph.py` | seconds |
| `data/processed/assistant/meta.csv`, `embeddings.npy`, `index_info.json` | `python scripts/build_index.py` | several minutes on CPU |
| `data/processed/forecast/predictions.csv` | unzip `predictions_phase3_pinned.zip`; do not regenerate (D-26, D-31) | seconds |
| MiniLM weights | the first run needs the internet once; the demo then runs offline | about 90 MB |
