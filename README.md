# Aviation Hazard Intelligence System (AHIS)

End-term AI project (BMU B.Tech CSE). An LLM reads NASA ASRS incident narratives, a verified knowledge graph explains causal
chains with A* search, and a forecaster tests whether LLM-extracted signal helps predict elevated hazard reporting
beyond raw report counts. A grounded RAG assistant answers questions with citations.

Start with `CLAUDE.md` (rules and layout), `docs/PROJECT.md` (the idea), `docs/PHASE0_CHECKLIST.md` (what to do now).

## Setup
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

## Try the pipeline on fake data (tests the code only)
```
python scripts/make_synthetic_asrs.py
python scripts/load_asrs.py --raw-dir data/raw/synthetic --out data/interim/synthetic_clean.csv
python scripts/sparsity_report.py --clean data/interim/synthetic_clean.csv --tag synthetic
```
Numbers from synthetic data mean nothing. Do not report them.

## Real data
Follow `docs/data_download_guide.md`. Raw data and API keys are gitignored; never commit them.

## Status
Phase 0. The code has unit tests on small fake files but has not yet been run on a real ASRS export.
# Aviation-Hazard-Intelligence-System
Overall idea of our project  :  Aviation safety reports → AI reads them → finds causes of hazards → verifies them → stores relationships in a Knowledge Graph → searches the causes → combines them with weather/traffic data → predicts risk → gives an explainable answer.  
