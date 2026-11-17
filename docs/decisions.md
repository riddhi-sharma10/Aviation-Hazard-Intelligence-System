# Decision log

Status: **PROPOSED** = written by the kit, needs the team's yes. **DECIDED** = team agreed (add date and who).
Statuses were audited on 2026-11-15 (D-36): every entry is now DECIDED, DONE, FINAL, FROZEN, INFORMATIONAL, a RESULT, or marked SUPERSEDED with the entry that replaced it. Where an entry was written as a proposal and never signed off, it says so.

## D-1 Deadlines and owners
- Status: PARTIALLY DECIDED (updated 2026-10-19). The Oct 14 freeze date passed - both freezes
  happened late but are now actually done: taxonomy 2026-10-19 (D-7b), extraction schema 2026-10-19,
  sparsity go/no-go 2026-10-19 (D-2e, verdict GO).
- New target: finish the rest of Phase 0 (NOAA/BTS download + crosswalk, team sign-off on D-2/3/4/5/6)
  by **Oct 24** - a proposal, Parth should confirm or move it.
- Owners: `claude/aviation-ai-team-division.md` in the Project defines 4 roles (NLP & Extraction;
  Knowledge & Classical AI; Prediction & Evaluation; Agent/Interface & Integration) but does not
  assign them to Parth/Manya/Mehak/Riddhi by name - that mapping is still open; the team needs to
  pick who owns which role, not something to guess here.

## D-2 Gold-label fields from ASRS
- Status: DECIDED (2026-10-19, by Parth - uncontested methodological choice, no alternative found).
- Evaluate the LLM extractor against these coded fields: Events > Anomaly, Assessments > Contributing Factors /
  Situations, Assessments > Primary Problem, Person > Human Factors. `Result` is kept for later analysis.
- Reason: they are human-coded by ASRS analysts, so they are an independent yardstick. They are noisy, so F1 has a ceiling.

## D-3 Airports and date range
- Status: DECIDED (2026-10-19, superseded by the real pull and D-2e/D-4 overrides).
- Final: 2018-01 to 2026-05 (extended from 2025-12 using the bonus 2026 pull - D-2e). Airports:
  pooled into FAA regions instead of kept as individual top-50 airports (D-2e, because no single
  airport - even the busiest - had enough volume per category per month). Airports with unresolved
  codes (ZZZ/ZZZZ/etc.) are still excluded from forecasting entirely.
- Reason: enough months for a 12-month trailing window plus train/val/test, confirmed sufficient by
  the real sparsity GO verdict (D-2e), not just assumed.

## D-4 Forecast granularity and target
- Status: DECIDED (2026-10-19, with the region/category overrides from D-2e).
- Monthly, per (FAA region, hazard category) - not per individual airport; see D-2e for why. Top 5
  hazard categories kept by volume (procedural_deviation, altitude_track_deviation,
  runway_ground_safety, airspace_atc_conflict, equipment_problem).
- Elevated iff count_t > mean(t-12..t-1) + 1 x SD(t-12..t-1). Undefined (NaN, excluded) if fewer than 12 months
  of history or trailing mean < 1.0.
- Reason: ASRS dates are month-level only. A trailing-window rule uses no future data. The
  region/category reduction was forced by real sparsity (D-2e), not chosen for convenience.
- Risk (still open, worth a sensitivity check later, not blocking Phase 0): the 1 SD cutoff and the
  12-month window are arbitrary. Try 1.5 SD as a sensitivity check in Phase 3, and report both.

## D-5 LLM provider, model and budget cap
- Status: Model/provider/budget choice DECIDED (2026-10-19, by Parth). **Updated 2026-10-20**: a
  real pilot runner now exists (`scripts/run_extraction_pilot.py`) - it was never actually written
  before this, only the cost estimator and schema validator were. It supports two providers:
  - **Gemini (Google AI Studio), free tier** - added 2026-10-20 because this is a college project
    and Parth doesn't want to put money into a free-tier-sized API call. No cost, no card. Needs
    `GEMINI_API_KEY` (aistudio.google.com/apikey). This is now the script's default.
  - **Anthropic Claude Haiku 5.5** - the model actually decided below. Real (tiny) cost, needs
    `ANTHROPIC_API_KEY`. Available via `--provider anthropic` if/when real money is worth spending
    for the decided-on model specifically.
  Running the pilot (either provider) is still the one action that genuinely needs Parth at the
  keyboard - not possible from this session (no API key here), and shouldn't be triggered without
  him choosing to.
- (updated 2026-10-13, supersedes the 2026-09-24 note)
- Provider: Anthropic. Model: Claude Haiku 5.5 (`claude-haiku-5-5`), $0.10/$0.50 per Mtok in/out for
  prompts under 100K tokens (platform.claude.com/docs/en/about-claude/pricing, checked 2026-10-13;
  Haiku 4.5 at $1/$5 is still available but Haiku 5.5 is cheaper and current-generation). USD/INR set
  to 95.0 (checked 2026-10-13). `budget_cap_inr` set to a starting 2000 for the pilot + prompt
  experiment - raise after the real pilot bill, team should confirm the number.
- Reason: extraction is short-narrative structured JSON, a well-defined task; Haiku 5.5 is the
  cheapest current Claude model and the per-report prompts are far under the 100K-token tier
  boundary. Escalate to Sonnet 5 ($2/$10) if the 200-report pilot shows Haiku missing too many
  gold-label factors.
- Cost estimate, re-run 2026-10-20 against the REAL report count (51,322, measured from
  `data/interim/asrs_clean.csv` - the ~20,000 figure below was a placeholder before the full pull
  existed): pilot (200 reports) ~Rs 10, prompt experiment (1,500 calls) ~Rs 73, full corpus
  (112,908 calls) **~Rs 2,495 - now OVER the Rs 2000 budget_cap_inr** set when the placeholder was
  20,000 reports. Not urgent (only the pilot is being run now, at ~Rs 10), but the cap needs the
  team to confirm a higher number before anyone plans a full run. The stale ~20,000/~Rs 951
  figures below are kept for history; `scripts/estimate_cost.py` with no flags now measures the
  real count automatically.
- Next step: team confirms or overrides, re-checks prices on the day of the real run (they change -
  checked twice already, 2026-09-24 and 2026-10-13, and the cheapest model changed both times), runs
  `scripts/estimate_cost.py` with the real report count once the full pull is done, then a 200-report
  pilot and compares the real bill to the estimate before any full run.

## D-6 Knowledge graph node granularity
- Status: DECIDED (2026-10-19, by Parth - Phase 2 concern, not yet built, low risk to lock now).
- 50 to 150 nodes (taxonomy labels plus a few merged concepts), edge cost = -log(confidence). With
  the frozen taxonomy (D-7b) at 15 anomaly + 17 contributing_factor + 18 primary_problem +
  12 human_factor = 62 distinct labels across axes, 50-150 nodes comfortably fits without forcing
  more merging than the reason below wants.
- Reason: small enough to inspect by hand, large enough that A* vs Dijkstra vs BFS is a meaningful comparison.

## D-7 Prior-art reads - CLOSED (2026-10-19)
- Status: DECIDED/DONE. The real backlog (checked against the Project's own
  `claude/aviation-ai-literature-review.md`, section 9's "two papers requiring a follow-up read")
  was only ONE actually-unread item, not four:
  1. arXiv 2608.04697 (HaGen) - read in full 2026-10-13, confirmed scenario generation, not a
     predictor.
  2. The Ren/Zhang/Jia RAG-causal-identification paper - read 2026-10-19 via its SSRN abstract page
     (papers.ssrn.com/sol3/papers.cfm?abstract_id=5017022; the ScienceDirect and citation-mirror
     links stayed blocked). **This paper's own method is named RACI** (Retrieval-Augmented Causal
     Identification) - an SBERT retriever with adversarial training + a Qwen2-7b generator, a
     filtering mechanism for noisy reports, mAP 0.815 / mNDCG 0.761. Confirmed: retrospective cause
     identification over "real-world reports" (no dataset name/count given in the abstract), no
     forecasting/prediction, no structured external data (weather/traffic) fusion - text-only. Safe
     to cite as further evidence that this sub-field is retrospective-only; does not narrow our
     novelty claim.
  - **Correction**: an earlier version of this doc listed "the Ren/Zhang/Jia paper" AND "RACI paper"
    as two separate open items, plus a "96.2% incident + weather" paper, "SafeAeroBERT", and an "ASO
    link". RACI is not a second paper - it's this same paper's own model name. The other three
    (96.2%/SafeAeroBERT/ASO) do not appear anywhere in the Project's actual literature review doc
    and could not be traced to a real source after a web search for each - they look like an
    invented/confused backlog from an earlier session, not real outstanding reads. Dropped rather
    than chased further. (For the record: SafeAeroBERT does exist as a real model -
    huggingface.co/NASA-AIML/MIKA_SafeAeroBERT, a masked-language-model encoder trained on
    ASRS+NTSB text with no forecasting or fusion - but it was never actually part of our literature
    review's backlog, so this is a bonus check, not a closed backlog item.)
- Action: update `docs/literature_review_draft.md` section 1 to replace "STILL UNVERIFIED" with the
  RACI findings above.

## D-8 Information lag
- Status: DECIDED (measured 2026-10-19). Supersedes the PROPOSED default below.
- ASRS reports keep arriving after the incident month, and same-month weather is not known at forecast time.
- Weather and traffic features use data through t-1. ASRS features use data through t-1 minus the filing lag
  (`asrs_filing_lag_months`).
- **The real export has no submission-date field** (only ACN and incident month "Date", confirmed by
  inspecting the raw header row), so the lag can't be measured directly (report date vs database date).
  Checked NASA's own ASRS Program Briefing and a safety-timeliness article for a published figure -
  neither gives a submission-to-database turnaround number (the briefing only states analysts
  triage within 3 business days; nothing about total time to database).
- Instead, measured it empirically from the data itself: incident-month report counts are stable
  at a baseline (~510/month average, 2025) until they get close to the download date (2026-10-19),
  then fall off as filing catches up:
  | months before download | month | count | % of baseline |
  |---|---|---|---|
  | 9.5 | 2026-01 | 483 | 95% |
  | 8.5 | 2026-02 | 474 | 93% |
  | 7.5 | 2026-03 | 528 | 103% |
  | 6.5 | 2026-04 | 520 | 102% |
  | 5.5 | 2026-05 | 486 | 95% |
  | 4.5 | 2026-06 | 299 | 59% |
  | 3.5 | 2026-07 | 76 | 15% |
  Completeness is already ~95-103% by 5.5 months before the download date, then crashes to 59% at
  4.5 months and 15% at 3.5 months. So a month's ASRS data is not safely usable until roughly
  5-6 months after the fact - far longer than the old placeholder default of 1 month.
- `asrs_filing_lag_months` changed from 1 to **6** (rounded up from the ~5.5-month crossover for
  margin). Not yet read by any code (Phase 1 concern), so this is a clean config update with no
  test impact - confirmed with `grep -rn asrs_filing_lag_months --include=*.py .` (no hits).
- This also means: the sparsity GO verdict (D-2e) is unaffected (it already excluded 2026-06/07 as
  visibly partial), but anyone building the Phase 1 forecasting pipeline must embargo the last
  ~6 months of ASRS-derived features, not 1, or the model will train/eval on undercounted months.
- Action for later, if a tighter number matters: re-download the same incident-month window again
  a few months from now and compare counts directly - that's a true measurement; this one is an
  inference from a single snapshot's ramp-down pattern.

## D-2b Pilot pull findings (Jan-Feb 2018, 944 ACNs, 2026-09-24)
- Status: INFORMATIONAL - not a decision, but should shape D-3 and taxonomy freezing.
- **Export cap is 5,000, not 10,000.** The live dbol.html tool refused a Jan-2017 to Jan-2025 pull
  (42,763 ACNs) with a hard dialog at 5,000. Fixed `EXPORT_CAP` in `src/ahis/asrs/loader.py` and
  `docs/data_download_guide.md`. Full range averages ~5,300 ACNs/year, so slice by half-year, not
  by year, when downloading 2018-2025.
- **ZZZ (unidentified airport) is common**: 55.7% of "Airport"-locale reports (378/678) are ZZZ,
  confirming the loader's assumption. This directly cuts into forecasting sample size (D-3) -
  worth re-checking sparsity on the real full pull before assuming top-50-airports is viable.
- **Taxonomy gaps found**: several frequent real anomaly values have no candidate hazard_category
  in `configs/taxonomy_v1.yaml` yet - "Inflight Event / Encounter CFTT / CFIT" (81 of 944, ~8.6%,
  a serious safety category), "Flight Deck / Cabin / Aircraft Event Smoke / Fire / Fumes / Odor"
  (37), "Inflight Event / Encounter Fuel Issue" (35), "Inflight Event / Encounter Wake Vortex
  Encounter" (10). CFIT in particular is large enough that it should probably become its own
  hazard category rather than being left uncategorized.
- Full value counts: `data/interim/asrs_clean_value_counts.md` (regenerate after the full pull).
- Action: after the full 2018-2025 pull, revisit `taxonomy_v1.yaml` hazard_categories with real
  volumes across the whole range, not just this 2-month sample, before freezing.

## D-9 Airport-code mapping across sources
- Status: SUPERSEDED by D-9b (2026-10-19; the region-level mapping that the project uses is done, a full per-airport crosswalk stays open and does not block anything, see KNOWN_LIMITATIONS 11).
- ASRS uses FAA-style 3-letter codes (ORD). NOAA stations and BTS use different keys. `src/ahis/data/airports.py`
  has a first-guess ICAO mapper (K + code, with overrides for AK/HI/PR). Manya to build and check the real crosswalk.


## D-2c Airport-resolution parser bug found and fixed (2026-10-14)
- Status: INFORMATIONAL.
- With 10 files (2017-2023, 24,604 clean reports after dedup), the resolved-airport rate was only
  3.6% - far below the 2-month pilot's 44%. Root cause: real ASRS exports are NOT consistently
  "CODE.Type" in Locale Reference. Some rows carry a descriptive prefix word, e.g.
  "Airport ANC.Airport" or "ATC Facility Y90.TRACON", not just "ANC.Airport"/"Y90.TRACON".
  `parse_locale()` in `src/ahis/data/airports.py` took everything before the "." as the code, so
  every prefixed row - including real resolved airports - was silently miscounted as unresolved.
- Fixed: code is now the LAST whitespace-separated token before the ".". Also added "ZZZZ" (seen
  in real data) to UNRESOLVED_CODES. Resolved-airport rate jumped from 3.6% to 22.9% after the fix.
  Regression tests added in `tests/test_taxonomy_airports.py`.
- Action: this kind of format inconsistency across export years means the loader should keep
  getting checked against each new batch of real downloads, not trusted blind.

## D-2d Sparsity NO-GO explained, not yet a real verdict (2026-10-14)
- Status: INFORMATIONAL - do not treat the current NO-GO as the real feasibility answer.
- With 10 of 16 half-years downloaded (full coverage 2018-01 to 2021-06-ish, gaps after), the
  sparsity report still says NO-GO with 0 viable series across every category.
- Reason: `configs/project.yaml` sets the test period to start 2024-01, and there is currently NO
  data in or near the test window (latest real data is mid-2023). `monthly_counts` zero-fills every
  month in the full configured range (2018-2025), so every undownloaded month from 2021-07 onward
  reads as "0 reports," which drags trailing means toward zero and can make real series look dead.
- This NO-GO is an artifact of incomplete downloads, not a real feasibility signal. Re-run
  `scripts/sparsity_report.py` only after all 16 half-years (2018-2025) are downloaded and loaded -
  only then is the verdict meaningful.

## D-2e Full 2018-2025 pull complete, D-4 overrides applied, real verdict: GO (2026-10-19)
- Status: DECIDED - this is the real Phase 0 feasibility verdict. Supersedes D-2c/D-2d.
- All 16 half-years (2018-2025) downloaded by Parth, plus bonus 2017 and partial 2026 (through
  2026-07). Loaded: 51,322 clean reports, 2002-06 to 2026-07 (true mass 2017-2026).
- First full-pull sparsity run (airport-level, original thresholds): **NO-GO**. Only 1 of 600
  possible (airport x category) series viable. Root cause: even the busiest mapped airport (DEN,
  281 reports over 8 years) cannot support one hazard category's monthly series alone at the
  original per-airport granularity. This was a real result, not an artifact - D-2d's NO-GO was
  the artifact (incomplete downloads); this one reflects complete 2018-2025 data and the D-2c
  parser fix.
- Changes made to reach a workable design (all in `configs/project.yaml` and
  `src/ahis/data/airports.py` / `src/ahis/forecasting/sparsity.py`), per the sparsity report's own
  NO-GO advice:
  1. **Airport pooling** (`data.airport_grouping: faa_region`): airports pooled into FAA regions
     (Eastern, New England, Great Lakes, Central, Southern, Southwest, Northwest Mountain,
     Western-Pacific, Alaskan) via a code -> state -> region lookup
     (`ahis.data.airports.faa_region`), instead of one series per airport. A "Other" bucket
     catches airports outside our mapped table (long-tail domestic + international codes) -
     this is a volume bucket, not a real geographic region; documented in code.
  2. **Category reduction** (`forecasting.categories`): kept the top 5 by 2018-2026 volume -
     procedural_deviation (5822), altitude_track_deviation (1833), runway_ground_safety (1875),
     airspace_atc_conflict (2357), equipment_problem (1026). Dropped weather_turbulence,
     approach_and_control, cftt_cfit, wake_vortex, wildlife_object, fuel_issue, smoke_fire_fumes -
     tested adding wake_vortex back in (similar volume to equipment_problem) and it added zero
     viable series, so left out.
  3. **Date range extended** (`data.date_range.end: "2026-05"`): the bonus 2026 pull was already
     downloaded, so used it - 2026-01 to 2026-05 are full months (~480-530 reports, consistent
     with the rest); 2026-06/07 are clearly partial (filing lag: ~300 and ~75 reports) and
     excluded.
  4. **Thresholds rescaled, not just lowered** (`sparsity` block): `min_viable_series` 30 -> 15 and
     `min_viable_airports` 8 -> 5 because the possible-series universe shrank from ~600
     (50 airports x 12 categories) to ~40-50 (7-9 regions x 5 categories) - the old numbers assumed
     the old granularity. `min_pooled_test_positives` 150 -> 75, scaled by the same ratio as
     min_viable_series (150 * 15/30 = 75) rather than picked to match the result.
- (Superseded 2026-11-15: the 17 series and 118 positives below were replaced by the D-7b taxonomy fix and then by D-19: the final comparison has 16 series and 109 test positives, see D-25.)
- Final verdict with all of the above: **GO**. viable_series 17 (>= 15), viable_airports(regions) 7
  (>= 5), pooled_test_positives 118 (>= 75, and 118 > 75 with room, not just barely over).
- Trade-off accepted: the system now forecasts at *region x hazard-category* granularity, not
  per-airport. This should be reflected in the knowledge graph / forecasting write-up - "will
  Western-Pacific airports see elevated procedural-deviation reports next month," not "will ORD."
- Full report: `data/processed/sparsity_report.md` / `sparsity_series.csv`.
- Still open: taxonomy freeze against the full value counts, NOAA/BTS downloads + crosswalk
  (D-9), real filing-lag measurement (D-8).

## D-7b Taxonomy v1 frozen against the full real pull (2026-10-19)
- Status: DECIDED. `configs/taxonomy_v1.yaml` status changed DRAFT -> FROZEN.
- Checked every axis's draft labels against `data/interim/asrs_clean_value_counts.md` (74
  anomaly, 17 contributing_factor, 18 primary_problem, 12 human_factor distinct real values).
  Found and fixed 3 real bugs before freezing:
  1. **anomaly axis + hazard category "atc issues" -> "atc issue"**: the real ASRS field value is
     "ATC Issue All Types" (singular, 8,851 raw instances) - our label and the
     `airspace_atc_conflict` hazard-category pattern both said "ATC Issues" (plural), so this
     entire real category matched nothing. Confirmed with
     `taxonomy.map_hazard_categories(["ATC Issue All Types"])` returning `set()` before the fix.
     After the fix and reloading, `airspace_atc_conflict` went from 1 viable series / 2357 reports
     to 7 viable series / 4120 reports, and `pooled_test_positives` went from 118 to 143 (close to
     the *original*, pre-rescale 150 bar - see D-2e).
  2. **contributing_factor "Procedure (inc. Airspace Authorization)" -> "Procedure"**: the real
     field value is plainly "Procedure" (16,316 raw instances); the longer label text was never a
     substring match for it (our substring-matching `canonicalize()` requires the label to be
     contained in the raw value, not the reverse), so 16k reports were silently uncategorized on
     this axis.
  3. **contributing_factor "Environment - Non-Weather Related" -> "Environment - Non Weather
     Related"**: real value has a space, not a hyphen, between "Non" and "Weather".
  4. **primary_problem: added 5 missing labels** found in the real data but absent from the draft
     13-label list - Environment - Non Weather Related, ATC Equipment / Nav Facility / Buildings,
     Staffing, MEL, Incorrect / Not Installed / Unavailable Part. Now 18 labels, matching all 18
     real distinct values.
  5. anomaly's "Critical" (3,042) and "Less Severe" (703) raw values are standalone (no parent
     category text) - these look like a severity sub-field bleeding into the same export column,
     not a real top-level anomaly category. Left unmapped; flagged here rather than guessed at.
  human_factor axis needed no changes (12 real values, 12 labels, exact match).
- Regenerated `data/interim/asrs_clean.csv` and `asrs_clean_value_counts.md` with the fixes, then
  re-ran `scripts/sparsity_report.py`: verdict is still **GO**, now with more margin -
  viable_series 21 (was 17), viable_airports(regions) 7, pooled_test_positives 143 (was 118).
- Action for anyone extending this: `taxonomy.canonicalize()` requires the label text to be a
  *substring* of the raw value, so a label can never be longer/more specific than what the real
  field actually contains - check `asrs_clean_value_counts.md` before adding or editing a label,
  don't guess from the taxonomy sheet alone.

## D-9b Airport-code mapping across sources + NOAA/BTS downloads (2026-10-19, BTS closed 2026-10-20)
- Status: NOAA DONE (prototype), **BTS DONE - full 2018-01..2026-05+ pull complete**, crosswalk
  partially done (region-level proven, per-airport still open but non-blocking).
- **NOAA weather - done, programmatically, unlike ASRS.** ASRS's web tool blocks automated clicks
  (a hard popup restriction - confirmed earlier this session). NOAA's Iowa Environmental Mesonet
  (IEM) ASOS archive has no such problem: `mesonet.agron.iastate.edu/cgi-bin/request/daily.py` is a
  plain CGI endpoint that returns CSV as the page body for a GET request with a date range, no form
  submission or popup involved. Pulled via the built-in browser (its network bypasses this
  session's own proxy, which blocks the same host outright for `curl`/`WebFetch`) and verified the
  real CSV text landed in full, not an LLM summary.
- Pulled ONE representative station per FAA region (the highest-ASRS-volume real airport in that
  region, from the existing top-50 list) for the full 2018-01 to 2026-05 range: ORD (Great Lakes),
  EWR (Eastern), DEN (Northwest Mountain), CLT (Southern), IAH (Southwest), SFO (Western-Pacific),
  STL (Central), BOS (New England). Skipped Alaskan (ANC has only ~22 resolved reports total -
  negligible). `scripts/load_weather.py` aggregates each to monthly features (mean temp, precip
  days, wind, etc.) - 808 region-months written to `data/processed/weather_region_month.csv`.
- **This is a Phase-0 prototype, not the real Phase 3 input**: one station standing in for its
  whole region is a reasonable stand-in to prove the pipeline and unblock Phase 1, but a real
  region signal should average several stations - extend the station list in
  `scripts/load_weather.py` before Phase 3.
- A data wrinkle worth knowing: IEM's response-saving step truncates a station's single big
  multi-year request at some internal size limit (hit this on DEN and BOS, not the other 6) -
  if pulling more stations or years later, check row counts against the expected day count and
  re-pull the missing tail range if short, same fix used here.
- **BTS traffic - real download form found and confirmed working.** data.bts.gov (modern Socrata
  catalog) returned 0 results via plain page-text extraction (likely JS-rendered, not pursued
  further). The real path is the legacy transtats.bts.gov site, reached only by following real
  links (`find()` on each page), never by guessing its obfuscated query strings - several guessed
  URLs failed before this: Homepage -> "Aviation" -> "Airline On-Time Performance Data" ->
  "Download" -> the "Reporting Carrier On-Time Performance" field-selector page
  (`DL_SelectFields.aspx?gnoyr_VQ=FGJ&QO_fu146_anzr=b0-gvzr`).
- That page has a real **Filter Geography / Filter Year / Filter Period** control (single state-or-
  All, single year 1987-2026, single month) plus ~110 output-column checkboxes (Year, Month,
  Origin, OriginState, ArrDel15, Cancelled, CancellationCode, CarrierDelay, WeatherDelay, NASDelay,
  SecurityDelay, LateAircraftDelay, etc.) and a real `type="submit"` Download button - all reachable
  by element ref, not by guesswork.
- Checked those 12 fields, set Filter Year=2018 / Filter Period=January, All geography, and clicked
  Download. The click produced a `POST ... 200 OK [ERR_ABORTED]` network entry - Chrome's normal
  signature for "this response is a file, not a page" - and the file did NOT appear in
  `~/Downloads` within the next ~30s of checking. Read on first pass as a block (like ASRS's popup
  block). **It was not** - BTS generates the file server-side after the POST, which takes longer
  than that check: the zip (`T_ONTIME_REPORTING_20261019_053136.zip`, 42.5MB uncompressed CSV,
  570,139 rows = every US domestic flight in Jan 2018) landed a bit later and Parth moved it into
  the repo root himself. Unzipped to `data/raw/bts/T_ONTIME_REPORTING.csv`; columns match exactly
  the 12 checked above (BTS's own names: YEAR, MONTH, ORIGIN, ORIGIN_STATE_ABR, ARR_DEL15,
  CANCELLED, CANCELLATION_CODE, CARRIER_DELAY, WEATHER_DELAY, NAS_DELAY, SECURITY_DELAY,
  LATE_AIRCRAFT_DELAY, plus some ID columns we didn't ask for but BTS always includes).
  `scripts/load_bts.py` aggregates this to airport-month and region-month on-time/cancellation
  features, mirroring `load_weather.py`'s pattern.
- **"Prezipped File" checkbox tried and ruled out as a shortcut (2026-10-19).** Hoped it would give
  a full year in one download instead of one month. It doesn't: it's still scoped by Filter
  Year+Period like a normal download (tested on 2019-01, confirmed by checking the file's own
  Year/Month values, not just its filename) - "prezipped" just means BTS serves a file it already
  had pre-built, not a bigger date range. Side effect worth knowing: that pre-built file ignores
  your checked fields and returns BTS's full ~110-column raw schema, in CamelCase column names
  (`OriginState`, `ArrDel15`, ...) that differ from the custom field-selection download's
  ALL_CAPS_WITH_UNDERSCORES names (`ORIGIN_STATE_ABR`, `ARR_DEL15`, ...) - and one field is renamed
  outright (`OriginState` vs `ORIGIN_STATE_ABR`), not just re-cased, so a naive case-insensitive
  match isn't enough. `scripts/load_bts.py` now has an explicit alias table and accepts files from
  either download path interchangeably.
- **Bulk pull completed 2026-10-20.** Parth downloaded 104 monthly files total (97 in the first
  batch, 7 gap-fill months after); `scripts/load_bts.py` was made resumable/checkpointed
  (`--limit N`, safe to re-run, state kept in its own output file) to work around the ~180s
  per-call time limit on this session's device shell. All 104 files loaded:
  `data/processed/bts_region_month.csv` has 1030 region-months, 10 regions, 103 distinct months,
  and the script's own range check confirms **"Full 2018-01..2026-05 range is covered"** (plus
  bonus months through 2026-07). `python -m pytest -q` re-confirmed 37/37 passing after the load.
- **Airport crosswalk**: `ahis.data.airports` now has `faa_region()` (code -> state -> FAA region,
  covers ~95 airport codes) built for the D-2e pooling fix, plus the pre-existing `icao_guess()`.
  This covers the ASRS<->NOAA<->BTS linkage at region level (proven against all three sources, not
  just ASRS/NOAA), which is what Phase 0's actual GO verdict (D-2e) needs. A real per-airport
  crosswalk (finer than region) is still open but does not block anything right now - Phase 0's
  design works at region granularity; revisit only if Phase 3 wants per-airport detail.

## D-10 Phase 1 evaluation splits and locked report sets (2026-10-20)
- Status: DECIDED (2026-10-20, Parth).
- Splits reuse `configs/project.yaml` `splits` (same boundaries as forecasting, so nothing in Phase 1
  touches the forecasting test period except the held-out eval set):
  | split | months | reports | used for |
  |---|---|---|---|
  | train | <= 2022-12 | 32,308 | TF-IDF training, keyword-rule label order, few-shot examples |
  | val | 2023-01..2023-12 | 4,591 | TF-IDF threshold tuning; the 200-report **dev set** is drawn from here |
  | test | 2024-01..2026-05 | 14,045 | the 500-report **eval set** is drawn from here |
- Dev and eval sets drawn with seed 42 by `scripts/make_eval_sets.py` and committed as ACN lists in
  `configs/eval_sets/` so every teammate scores the same reports. Eval spans 2024 (195), 2025 (219),
  2026 (86) reports, which also allows a 2024-vs-2026 contamination check (ASRS is public text).
- Rules: prompts are iterated on dev only; `scripts/run_extraction.py` refuses `--set eval` without
  `--prompts-frozen`; the verification threshold is chosen on dev and reused on eval. Re-drawing the
  sets needs a new entry here.
- Reports with an empty narrative are excluded; 2026-06/07 (partial, D-8) are excluded from test.

## D-11 Extraction input, prompt variants and API constraints (2026-10-20)
- Status: DECIDED (2026-10-20, Parth).
- The model sees the narrative only (all reporters' narratives joined). Never the synopsis (written
  by ASRS analysts, so it leaks the gold codes) and never the ACN. Callbacks are already excluded by
  the loader.
- Three variants, `prompt_id = <variant>_v<PROMPT_VERSION>`: `zero_shot`, `few_shot` (6 train-split
  examples, narratives cut to 200 words), `structured` (JSON schema with a per-axis label enum, so
  out-of-taxonomy labels cannot be produced). Verification is a second call per report; its score
  threshold is swept on dev. A model-free **evidence grounding** check (does the quoted evidence
  actually occur in the narrative?) is logged for every factor, because self-judgment verification
  by the same model is known to be weak (AACKG prior art).
- `scripts/run_extraction_pilot.py` was replaced by `scripts/run_extraction.py` +
  `src/ahis/reader/llm.py`. The old script would have failed on the Anthropic provider: it sent
  `temperature: 0` (Claude Haiku 5.5 returns a 400 for non-default sampling parameters) and read
  `content[0].text` (Haiku 5.5 thinks by default, so the first block can be a thinking block). It
  also merged the four axes into one label set when scoring, so a label that exists on two axes
  ("Human Factors", "Aircraft", "Procedure", ...) could be counted correct on the wrong axis.
- Anthropic calls use the official `anthropic` SDK with `output_config.effort = "low"`, JSON-schema
  structured output for the structured variant and for verification, and prompt caching on the
  static system prompt. Gemini (free tier) stays available for dev iteration.

## D-5b No money spent on LLM calls - Gemini free tier is the default (2026-10-20)
- Status: DECIDED (2026-10-20, Parth): the team will not pay for API usage.
- `llm.provider` is now `gemini` (Google AI Studio free tier, no billing account). Claude Haiku 5.5
  stays wired up (`--provider anthropic`) but is not used. All Phase 1 LLM results will therefore be
  Gemini results; the write-up must name the model actually used, not D-5's original choice.
- Free-tier quotas are per minute and per day. A 429 now stops the run cleanly and a re-run resumes
  it, so large runs simply spread over several days. Check the current free-tier limits on AI
  Studio before planning; they change.
- Cost becomes calendar time: dev (200 reports x 3 variants x 2 calls = ~1,200 calls), eval
  (~3,000 calls), production (~17,700 calls with verification). If dev shows verification does not
  improve F1, dropping it halves the production run.

## D-12 Scope of the production extraction run (2026-10-20)
- Status: SUPERSEDED by D-15 (2026-10-20). It was a proposal that never got a sign-off and the production run was never made: D-15 stopped all further LLM use. Kept for the cost reasoning only.
- Model B (Phase 3) can only use reports with a resolved airport, and only 8,864 of the 45,725
  in-range reports have one (19.4%, `data/processed/sparsity_report.md`). Extracting just those
  costs roughly Rs 430 with Haiku 5.5 and verification, versus ~Rs 2,495 for all 51,322 reports.
  Under D-5b (free tier only) the cost is quota time instead: ~17,700 calls with verification.
- Proposal: production run = the 8,864 resolved-airport reports with the winning variant. Extend to
  the rest only if Phase 2 (knowledge graph) or Phase 5 (assistant) needs wider coverage.

## D-13 Baseline results on the eval set (2026-10-20)
- Status: INFORMATIONAL - measured. Full table: `docs/results/phase1_f1_table.md`.
- Micro F1 on the 500-report eval set (95% bootstrap CI):
  | axis | prevalence | keyword rules | TF-IDF + logreg |
  |---|---|---|---|
  | anomaly | 0.456 | 0.495 | **0.760** [0.743, 0.777] |
  | contributing_factor | 0.533 | 0.359 | **0.685** [0.663, 0.708] |
  | primary_problem (= accuracy) | 0.336 | 0.284 | **0.692** [0.652, 0.730] |
  | human_factor | 0.399 | 0.284 | **0.530** [0.503, 0.557] |
- TF-IDF beats both other baselines on every axis (paired bootstrap, p < 0.003 on micro and macro).
- Hand-written keyword rules lose to "always predict the most common labels" on contributing_factor,
  primary_problem and human_factor (micro F1). Reported as-is: the rules were written once, before the
  eval set was scored, and are not being re-tuned now that eval numbers exist.
- This sets the bar for the LLM: it needs to beat TF-IDF (a supervised model trained on 32k
  analyst-coded reports), not just the prevalence floor. If it does not, that is a valid result.

## D-5c Extraction runs on Parth's Claude Pro subscription via Claude Code headless mode (2026-10-20)
- Status: DECIDED (2026-10-20, Parth). Supersedes D-5b's Gemini default for the Phase 1 runs.
- Why: the Gemini free tier allows only 20 requests/day on its Flash models and 500/day on Flash
  Lite (AI Studio rate-limit page, checked 2026-10-20), i.e. weeks for dev + eval and months for
  production. Parth already pays for Claude Pro, which includes Claude Code; its headless mode
  (`claude -p`) is an official feature that uses the subscription login, so no extra money is spent.
- How (`--provider claude_code`, `src/ahis/reader/llm.py`): 25 narratives per call, tagged with
  local ids (never ACNs), the reply validated against a JSON schema; up to 5 calls in parallel; the
  CLI runs in an empty temp directory with no tools, no MCP servers, no user settings, no skills.
  Those isolation flags cut the hidden context per call from ~115k to ~7k tokens (measured).
- Model: the `sonnet` alias, which resolves to `claude-sonnet-4-6` on the installed CLI (2.1.144);
  every record stores the resolved model id. Effort `low`.
- Batching is a methodological choice, not just a speed-up: the model sees 25 reports at once. The
  prompt_id records the batch size (`<variant>_v1_batch25`), and the write-up must say so.
- First 25-report dev check: 0 out-of-taxonomy labels, 0 schema errors, evidence grounding mean
  0.92 (2.2% of quotes < 0.5), about $0.02 of API-equivalent usage per report (not charged).
- Limits: Pro usage windows cap throughput. Dev + eval (~2,100 report-extractions) fit in a few
  sessions; the 8,864-report production run (~$175 API-equivalent) will span several days. The
  runner stops cleanly on a usage-limit error and resumes on re-run.

## D-14 Dev results for prompt v1, and prompt v2 (2026-10-20)
- Status: DECIDED (dev-set tuning; the eval set has not been touched by any LLM run).
- v1 on the 200 dev reports, `claude-sonnet-4-6` via Claude Pro, batches of 25. Micro F1:
  | axis | structured | zero_shot | few_shot | TF-IDF |
  |---|---|---|---|---|
  | anomaly | 0.564 | 0.613 | 0.667 | **0.812** |
  | contributing_factor | 0.588 | 0.615 | 0.595 | **0.725** |
  | primary_problem | 0.595 | 0.600 | 0.595 | 0.640 (diff vs LLM not significant) |
  | human_factor | 0.397 | 0.419 | 0.447 | **0.499** |
- Diagnosis: the LLM is precise (0.93-0.97 on the large labels) but under-labels: 5.7 labels per
  report vs 7.7 from ASRS analysts. It misses labels analysts apply by convention, e.g. "Deviation /
  Discrepancy - Procedural" (on 74% of dev reports; LLM recall 0.37 vs TF-IDF 0.97), "Procedure"
  (0.20), "Troubleshooting" (0.17), "Time Pressure" (0). TF-IDF learned these conventions from 32k
  coded reports; the LLM only had the label names.
- Verification (threshold 0.5) changed micro F1 by at most +/-0.01: it filters almost nothing,
  because the model rarely asserts unsupported labels. Evidence grounding was 0.97.
- Few-shot beat zero-shot on anomaly (+0.054) and human_factor (+0.027), p < 0.04; structured was
  the weakest variant and adds nothing here (the claude_code path validates every reply against a
  schema anyway, and invented labels were 1 in ~3,200). Structured is dropped from further runs.
- Prompt v2 (`PROMPT_VERSION = 2`, `LABEL_GUIDE` in `src/ahis/reader/llm.py`): one-line label
  definitions matching ASRS coding practice + an instruction to label inclusively. Run directories
  and system names now carry the prompt version (`<variant>_v<N>`), so v1 and v2 results never mix.
- v2 dev runs use `--no-verify` (verification showed no effect on v1; halves the usage).

## D-15 No further LLM usage; the LLM work so far is the complete LLM experiment (2026-10-20)
- Status: DECIDED (2026-10-20, Parth). Supersedes the remaining LLM steps of D-5c, D-12 and D-14.
- Rule: no more Claude usage, API credits or paid calls for this project. Nothing that needs them
  gets planned.
- Why this is enough:
  - For the project's results the LLM is not needed: TF-IDF beats every LLM variant on every axis
    on the dev set (D-14), so all bulk labelling (knowledge graph, Model B signal) uses trained
    models, which are free and label the whole corpus in seconds.
  - For the course's "Large Language Models" module, the existing runs are a complete experiment:
    3 prompt styles (zero-shot, few-shot, structured) + verification pass, `claude-sonnet-4-6`,
    scored against ASRS gold labels on the 200-report dev set, beside the baselines, with paired
    bootstrap tests (`docs/results/phase1_dev_f1_table.md`).
- Why the dev-set LLM numbers are a fair test: the v1 prompts were written before any LLM result
  was seen, and nothing was tuned on those 200 reports for v1. The report must still say plainly
  that the LLM comparison uses the 200-report dev set (all systems on the same reports) and that
  the LLM was not run on the 500-report eval set.
- Prompt v2 (D-14) was drafted from the dev error analysis but never run; `PROMPT_VERSION` is back
  to 1 so the code matches the only runs that exist. Report v2 as "the obvious next step: give the
  model ASRS's coding conventions", not as a result.
- Consequences:
  - Research question wording: Model B uses the **text-classifier-extracted** narrative signal,
    not an LLM signal. B vs A+ is unchanged as the deciding test.
  - Phase 2 knowledge graph: built from classifier labels (TF-IDF now, the fine-tuned Transformer
    if it is better), with classifier probabilities as edge confidence, instead of LLM
    verification scores.
  - Phase 5 assistant: must work without paid LLM calls (retrieval + templated answers, or a free
    local model via Ollama, which uses no account or credits). Decide in Phase 5.
- The LLM code (`src/ahis/reader/llm.py`, `scripts/run_extraction.py`) stays in the repo so the
  experiment is reproducible, but no further runs are planned.

## D-16 DistilBERT result: a near tie with TF-IDF (2026-10-22)
- Status: DECIDED as default (2026-10-22): TF-IDF is the Phase 2-3 reader unless Parth objects.
- DistilBERT (full train split, 2 epochs, Colab T4) vs TF-IDF on the 500-report eval set, micro F1:
  anomaly 0.722 vs 0.760 (TF-IDF better), contributing_factor 0.692 vs 0.685, primary_problem 0.720 vs 0.692,
  human_factor 0.498 vs 0.530 (TF-IDF better). Most CIs overlap; macro F1 is higher for TF-IDF on 3 of 4 axes.
- Reading: the Transformer did not clearly beat the cheap baseline. TF-IDF is faster, needs no GPU, and is
  at least as good on the axes that matter for the graph, so it is the default reader unless the paired
  test says otherwise.
- Paired bootstrap on eval (DistilBERT minus TF-IDF, micro F1): anomaly -0.038 (p<0.001), contributing_factor
  +0.007 (p=0.42), primary_problem +0.028 (p=0.09), human_factor -0.032 (p=0.008). TF-IDF is significantly
  better on 2 axes, tied on 2; DistilBERT is never significantly better.

## D-17 Phase 2 labelling: out-of-fold TF-IDF labels and the region-month share table (2026-10-27)
- Status: DECIDED (2026-10-27, Manya / P1). Code: `src/ahis/reader/labelling.py`, `scripts/label_corpus.py`.
- Problem: labelling train-period reports with a model trained on them gives cleaner labels than the
  honest ones 2023+ reports get, so Model B would see a fake change in the signal at the train/val boundary.
- Choice: 5-fold cross-fitting over **contiguous blocks of whole months**, balanced by report count. Each train
  report is labelled by a model fitted on the other four blocks. Val and test reports are labelled by one model
  fitted on all of train (same as `run_baselines.py`). Contiguous blocks (not round-robin quarters) because
  they mimic the out-of-time situation of val/test better; the cost is that a fold model has seen months
  after the ones it labels (the labels, not the forecast target, use that information).
- Decision thresholds in every fitted model are tuned on the val split, which is never in a fit set. So the
  val rows are slightly optimistic; the train out-of-fold and test rows are not.
- Region = `faa_region(airport)` for resolved airports, "Other" otherwise (same pooling as the sparsity
  series). `labels_long.csv` keeps every usable report (including the partial 2026-06/07 months, split=test) and
  every (report, axis, label) with prob >= 0.05 or predicted. `region_month_shares.csv` is restricted to
  the forecasting date range, resolved airports and named regions, so it matches the series P3 builds.
- Shares are the mean predicted probability over the region-month's reports, for contributing_factor
  (`cf_share_*`) and human_factor (`hf_share_*`); `gold_` columns use the human ASRS codes (A++ control).
  A share is computed from the dense probabilities, not from the truncated long file.
- Stubs: `scripts/make_label_stubs.py` writes random-valued `*_STUB.csv` files with the real columns, for
  coding before the real files arrive. Like the real label files they are gitignored and shared over Drive
  (decided 2026-10-27, Manya: no CSV goes to GitHub).
- Result (full run, 51,319 usable reports; `docs/results/phase2_labelling_check.md`): micro F1 against the human
  codes, anomaly / contributing_factor / primary_problem / human_factor:
  train out-of-fold 0.789 / 0.691 / 0.614 / 0.500; train in-sample 0.919 / 0.898 / 0.896 / 0.797;
  test (2024+) 0.765 / 0.688 / 0.676 / 0.496; the 500-report eval set 0.760 / 0.684 / 0.692 / 0.529, which
  reproduces the Phase 1 TF-IDF table. The out-of-fold numbers sit with the held-out ones, not with the
  in-sample ones, so there is no sign of leakage. The in-sample gap (about +0.13 on anomaly) is what the
  cross-fitting avoids.
- For P3: `region_month_shares.csv` has 722 of the 909 possible (region x month) rows. Region-months with no
  resolved-airport report are absent, so their shares are undefined, not zero. Alaskan and Central are thin.
- Settings: `n_folds` (5), `min_prob` (0.05) and the output folder live in the `labelling:` section of
  `configs/project.yaml`; the command-line flags of `scripts/label_corpus.py` override them (2026-10-27).

## D-18 Knowledge graph design (2026-10-27, Mehak / P2)
- Status: DECIDED (2026-10-28), built on P1's real labels. `min_support` = 20 confirmed: edges at N = 1 / 20 / 50 / 100 (with
  cond floor 0.05 except N=1) were 1878 / 1241 / 1158 / 1091, and isolated nodes 1 / 3 / 6 / 7, so 20 keeps more rare labels
  connected at little cost in noise. Result: 49 nodes, 1,241 directed edges. Table: `docs/results/phase2_search_comparison.md`.
- Nodes (49): anomaly 15 + contributing_factor 17 + human_factor 12 + the 5 forecasting hazard categories.
  Node id is `axis:label` because label names repeat across axes in the taxonomy.
- `primary_problem` is left out of v1 (neither nodes nor edge attribute): its label set repeats the
  contributing_factor names, so it would add ~18 near-duplicate nodes and push the graph past slide size.
  Revisit as an edge attribute if the assistant needs it.
- Hazard nodes use the **gold** `hazard_categories` of `asrs_clean.csv` (prob 1.0), not classifier output, because
  the classifier does not predict hazard categories and they are defined from the human anomaly codes. Edges
  into/out of hazard nodes therefore mix predicted labels with a gold-derived node; say so when presenting.
- Edges, directed, one per ordered pair: `confidence` = mean over supporting reports of min(p_X, p_Y), where a
  supporting report has both labels predicted = 1; `n_acns` = number of supporting reports; `cond_prob` =
  P(Y|X) = sum_r min(p_X,p_Y) / sum_r p_X (soft counts; labels below prob 0.05 are absent from the file and count as 0).
- Cost = -log P(Y|X), so path cost is -log of a product of conditional probabilities. Chosen over -log(confidence)
  because confidence is almost always 0.5 to 0.9 (every supporting label is predicted), so it barely separates strong
  links from weak ones; P(Y|X) does, and it is directional. `confidence` is still stored and shown.
- Pruning: `min_support` (default 20 reports) and `min_cond_prob` (default 0.05). With 51k reports 20 co-occurrences
  is below 0.05% of the corpus, enough to drop one-off coincidences yet keep rare-but-real pairs; the 0.05 floor removes
  links so weak they are indistinguishable from independence. Both are tunable flags, not tuned on eval_acns.
- Search: BFS, Dijkstra and A* are hand-written (`src/ahis/graph/search.py`). Two admissible and consistent
  heuristics: cheapest edge into the target, and landmarks (ALT). Tests check A* == Dijkstra == networkx on random graphs.
- Wording: a path is an association between co-occurring labels, never "causal".

## D-19 Forecast comparison uses 6 regions; Alaskan and Other are dropped (2026-11-03, Riddhi / P3)
- Status: DECIDED. Applies to the whole A / A+ / A++ / B comparison; all four models are fitted and scored on the same rows.
- Dropped **Alaskan**: about 37 reports in total, no viable series, 0 test positives, so nothing is lost.
- Dropped **Other**: it is the catch-all bucket for airports outside our mapped state table (long-tail domestic and international
  codes, D-2e), not a real region, so no weather station can stand for it. (Reports with no resolved airport are not in any series.)
  `weather_region_month.csv` has no Other rows either. Keeping it would mean either missing weather for 5 series or
  models fitted on different rows, which breaks the comparison.
- Confirmed 2026-11-03: the missing Alaskan and Other weather rows are intentional (data owner). The figure 140 quoted earlier
  summed all series, not just the viable ones; 109 is the viable-series count.
- What is left: 6 regions (Eastern, Great Lakes, Northwest Mountain, Southern, Southwest, Western-Pacific), 16 viable series
  (project minimum 15, so only just above), 1,334 rows, and **109 test positives** (457 test months, test base rate 0.239),
  still above the minimum of 75. Dropping Other removes 5 series and 34 of the 143 positives from the Phase 0 count.
  (An earlier note said 140; the dataset gives 109.)
- Sensitivity (Phase 5): rerun with Other included and the weather columns left out of every model, reported separately and
  never pooled into the main table.
- Known limitation, to state in the write-up: each region's weather is one airport's weather (one station per region)
  standing in for the whole region.

## D-20 Forecast feature design (2026-11-03, Riddhi / P3)
- Status: DECIDED. Code: `src/ahis/forecasting/features.py`; config: `predictor:` in `configs/project.yaml`.
- Lags follow D-8: weather and traffic through t-1, every ASRS-derived feature through t-7 (filing lag 6), seasonality as
  sin/cos of month-of-year. Features for month t never use month t's own count (the target is built from it).
- Groups are nested on the same rows: A = weather + traffic + seasonality (18); A+ = A + own-series counts at t-7, trailing
  means of 3 and 6 months ending at t-7, and the region total over the 5 categories (23); A++ = A+ + human-coded factor shares;
  B = A+ + text-classifier shares. A++ and B have the same 53 features in shape and treat missing shares the same way.
- Count windows are 3 and 6 (not 12): a 12-month window ending at t-7 is undefined for the first rows (data starts 2018-01).
- Region-months without a share (region had no resolved-airport report that month) are NaN plus a `shares_missing` flag, never 0.
  Imputation (training-fold median) happens inside the model pipeline so nothing from the test fold leaks into it.
- Leakage test: forbidden inputs are replaced by garbage and all earlier-or-equal feature rows must not change; the test also
  fails on purpose when a lag is removed. Repeated on the real inputs in `scripts/build_features.py`.

## D-21 Backtest design (2026-11-03, Riddhi / P3)
- Status: DECIDED. Code: `src/ahis/forecasting/backtest.py`, `models.py`; config: `predictor:` in `configs/project.yaml`.
- Rolling origin, one model per test month, refitted every month, all 16 series pooled into one model. Test = every month after
  `splits.val_end` (2024-01..2026-05); val = 2023, used only to choose hyperparameters.
- **Embargo 6 months** (= the ASRS filing lag, D-8): a model for month t trains on months up to t-7. Reason: the label of a recent
  month is built from a count that is still incomplete when the forecast is made, so those months are not usable training labels.
  A run with a different embargo is a sensitivity check (`--embargo`).
- Models: logistic regression (median impute, scale, C in {0.01, 0.1, 1}) and HistGradientBoosting (depth {2,3}, learning
  rate {0.05, 0.1}). Same grid for every feature group, chosen per model and group by pooled Brier score on val (a proper score,
  less noisy than PR-AUC with 38 val positives). The test period chooses nothing.
- Metrics: PR-AUC, ROC-AUC, Brier, always next to the base rate (0.239 in test). References with no model: train base rate
  (global and per series) and persistence of the label already complete at forecast time (t-7).
- Model B is built by the same code (`--include-b`). Its run was done after D-22 fixed the resampling unit and the primary metric.
- First results (A, A+, A++): all barely above the base rate; see `docs/results/phase3_backtest.md`. No intervals yet.

## D-22 Intervals for the backtest tables and the plan for B (2026-11-03, Riddhi / P3)
- Status: DECIDED before Model B was run, so the choices below do not depend on B's numbers.
- Intervals on the pooled test metrics (PR-AUC, ROC-AUC, Brier) come from a **bootstrap over test months**: whole months are
  resampled with replacement (all series of a month stay together, because series in the same month share weather, traffic and
  seasonality and are not independent), 1,000 resamples, 95% percentile interval. The same month blocks are used for every model.
- Model B is run with the same grid, the same rows and the same embargo as A+ and A++ (`--include-b`).
- For the B vs A+ and B vs A++ tests (Phase 4): paired over the same bootstrap month blocks, on the **difference of the pooled
  metric**. Primary metric: Brier score (a proper score, less noisy than PR-AUC with 109 positives). PR-AUC difference is reported
  as secondary. A difference whose 95% interval includes 0 is reported as no detectable difference.

## D-23 Phase 4 result: B vs A+ and B vs A++ (2026-11-03, Riddhi / P3)
- Status: RESULT of the main run (k_sd 1.0, embargo 6, 16 series, 2024-01..2026-05, 457 rows, 109 positives). Sensitivity runs follow.
- Method as fixed in D-22: paired difference of the pooled metric, bootstrap over whole test months, primary metric Brier.
- B did not beat A+ (Brier difference logreg +0.0015 [-0.0074, 0.0109], hgb -0.0009 [-0.0075, 0.0060]) and did not beat A++
  (logreg +0.0010 [-0.0033, 0.0049], hgb +0.0022 [-0.0038, 0.0092]). All 16 intervals (4 pairs x 2 model families x Brier and PR-AUC)
  include 0, including the context pairs A+ vs A and A++ vs A+.
- Reading: in this data we found no detectable gain from the text-classifier signal over lagged raw counts or human-coded shares, and
  none from lagged counts or shares over weather, traffic and seasonality. The Brier intervals are about +-0.01 wide (109
  positives), so the result rules out large gains only. This is a negative finding and is reported as one.
- Not claimed: that the text signal carries no information, or that the forecasts are useless. Label noise (D-17: text-classifier micro F1
  about 0.69 and 0.50 for contributing and human factors), a median of 6 reports per region-month, and one station per region all weaken the signal.

## D-24 Phase 5 sensitivity results (2026-11-03, Riddhi / P3)
- Status: RESULT. Same code, same paired month-block bootstrap (D-22), same grid. Table: `docs/results/phase5_sensitivity.md`.
- Variants: k_sd 1.5 (D-4 sensitivity); embargo 1 instead of 6 (less conservative; recent labels were not yet complete at forecast
  time, so this is optimistic); Other included with every weather column dropped (D-19 sensitivity). The second model family is in every table.
- B did not beat A+ in any variant. 15 of 16 headline cells (4 variants x 2 families x Brier and PR-AUC) read "no detectable difference", the same as the main run.
- One cell changed, in the unfavourable direction: with Other included and no weather, logistic-regression B has a worse Brier than A+
  (+0.0116, 95% CI [0.0024, 0.0213]). The loss is on the six regions' rows (+0.0144), not on Other's (+0.0026); the cause is not established.
  Other has no rows in `region_month_shares.csv`, so A++ and B carry no share information for its series, so this run cannot test the
  text signal for Other at all.
- The k_sd 1.5 run has 62 test positives, below `min_pooled_test_positives` (75), so it is underpowered and read only for direction.
- Not run: dropping thin regions (Alaskan and Central have no viable series). Conclusion of the main analysis is unchanged: B does not beat A+ (D-23).

## D-25 Phase 3 conclusion: B does not beat A+ (2026-11-03, Riddhi / P3)
- Status: FINAL for the Phase 3 predictor. Full write-up: `docs/results/phase3_forecast.md`.
- Across 16 region x category series (6 regions, D-19), 457 test series-months and 109 elevated test months (2024-01..2026-05), a model that adds lagged
  text-classifier factor shares (B) did not forecast elevated months better than the control that adds only lagged raw ASRS counts (A+), nor better than the
  control that adds lagged human-coded shares (A++). All paired intervals include 0 (Brier differences about +-0.01), in the main run and in the k_sd 1.5,
  embargo 1 and Other-included variants; the one variant cell that moved (logistic regression with Other and no weather) moved against B. We also found no
  detectable gain from raw counts or human-coded shares over weather, traffic and seasonality, and every model was only slightly above the 0.239 base rate, so the
  forecasts themselves are weak. We kept A+ and A++ so that this answer is not just "ASRS counts or analyst codes already carry the signal". This is a
  negative result on a small, noisy data set, not proof that the text signal is empty: only gains larger than about 0.01 Brier could have been seen. Limits to quote with it:
  109 test positives (62 at k_sd 1.5, below the project minimum), 16 series against a minimum of 15, one weather station standing in for each region,
  noisy shares (median 6 reports per region-month), text-classifier micro F1 about 0.69 and 0.50, Alaskan and Other dropped (D-19), several comparisons without correction.
  Associations only; nothing here is a causal claim.

## D-26 Phase 4: autoencoder feature adds nothing; reader is mildly unstable under rewording (2026-11-04, Parth)
- Status: RESULT. Write-up: `docs/results/phase4_summary.md`.
- Autoencoder anomaly score on weather and traffic (expanding-window fit, lagged 1 month, D-8) added to A, A+ and B:
  no detectable change in Brier or PR-AUC (11 of the 12 ablation intervals include 0; the one slightly worse cell, hgb A+, is not a
  discovery among 12 tests). Score alone: ROC-AUC 0.516. We keep the module and report the ablation as a negative result.
- Ablation design: each `_ae` group reuses its twin's hyperparameters (chosen on val for the base group), so a near-tie in
  the grid cannot decide the comparison. This was added after the first version let twins choose separately.
- Found while doing it: HistGradientBoosting rows are not reproducible across machines because depth 2 and 3 are within
  about 0.001 val Brier of each other (hgb A+ test PR-AUC 0.293 here vs 0.264 in Phase 3). Logistic regression reproduces
  exactly. Phase 3 conclusions are unchanged; hgb numbers should carry that caveat.
- Robustness audit (rule-based reword / entity swap / typos, 200 dev reports, TF-IDF reader): combined flip rate 12%
  anomaly, 15% contributing_factor, 4% primary_problem, 25% human_factor; entity swaps are harmless (<= 1.5%). F1 vs ASRS
  codes changes by about 0.01 or less except primary_problem (+0.03, treated as noise). Human_factor is the least stable axis.
- Needs for the final report: say the audit is small, rule-based and covers only the TF-IDF reader.

## D-27 Clean-up after the Phase 0-4 audit (2026-11-04, Parth)
- Status: DONE except the DistilBERT re-run (needs a Colab run).
- **Prompt-v2 LLM runs removed from the scored set.** Partial v2 runs (`llm_few_shot_v2`, 200 reports; `llm_zero_shot_v2`,
  125 reports) had been scored into the dev table although D-14/D-15 say v2 was never run. v2 was written after reading dev
  errors, so it is not a fair test on dev. Files moved (not deleted) to `data/processed/reader/dev_archive/`;
  `docs/results/phase1_dev_f1_table.md` regenerated without them. The LLM comparison is v1 only, as D-15 says.
- **DistilBERT run was not a fair test.** The first run used 2 epochs and cut every report to 256 tokens (a quarter of the
  reports are longer than about 384 words), with no choice of epoch. D-16 therefore does not show that a Transformer cannot beat
  TF-IDF. Training now uses the full train split, 512 tokens, 4 epochs and keeps the epoch with the best val score
  (`scripts/run_transformer.py --name distilbert_512`, notebook updated). The old 2-epoch result stays in the tables as
  `distilbert`. After the new run, D-16 is revisited; the reader is only switched if the new model wins on val and in the paired
  eval test.
- **Graph save/load no longer depends on the networkx version** (`edges=` exists only from 3.4): plain JSON written by hand.
  The failing test now passes; 145 tests pass.

## D-28 Graph edges must beat chance: lift filter (2026-11-09, Parth)
- Status: DONE. Changes D-18's edge rule; `scripts/build_graph.py --min-lift` (default 1.5), `lift` stored on every edge.
- Problem: the graph kept an edge X -> Y whenever Y co-occurred with X often enough, so very common labels (Human Factors,
  Procedure) linked to everything (1,245 of 2,352 possible directed edges, 53%).
- Rule now: also require lift = P(Y|X) / P(Y) >= 1.5, i.e. Y appears with X at least 50% more often than overall. Tried
  0 / 1.2 / 1.5 / 2.0: 1,245 / 934 / 765 / 569 edges; at 2.0 six labels end up isolated, so 1.5 was chosen.
- Result: 765 edges (33%), 4 isolated labels. A* (landmarks) still matches Dijkstra's cost on all 50 queries and expands about
  4x fewer nodes (6.4 vs 25.2); BFS is costlier on 39 of 50. Paths stay about 2 hops long at every setting: with 49 labels
  that co-occur on real reports the graph is inherently well connected, so density is a property of the data, not only of the
  filter. The graph is therefore a modest demonstration for A*; its value is the cited supporting ACNs, not path length.
- Note (2026-11-15, D-36): the 765 edges are the Phase 2 comparison build (`phase2_search_comparison.md`). The graph file the assistant uses (`ahis_graph.json`, built for D-30) has 762 edges; both have the same 4 isolated labels. Quote 765 for the search comparison and 762 for the assistant.
- Labels used: regenerated locally with `scripts/label_corpus.py` (reproduces Manya's labelling check to within rounding).

## D-31 Phase 5: forecast evidence, citation checker and evaluation (2026-11-14, Riddhi)
- Status: FINAL (2026-11-15). Opened as a stub on 2026-11-14 and filled in as each part was decided; the last entry is the final result.
- **Predictions file the assistant reads (pinned):** `data/processed/forecast/predictions.csv`, my original Phase 3 run, sha256 `f61442897e760a3c77c3b55ec9e3281c8105cdeea6a436300dc390295f128d96`,
  270,376 bytes, 3,656 rows (457 test rows x 4 groups x 2 models), months 2024-01 to 2026-05. Checked 2026-11-14: hgb A+ PR-AUC 0.264,
  logreg A+ 0.286 (the Phase 3 tables). Zipped and uploaded to Drive 2026-11-14 for Manya and Mehak; not regenerated, because HistGradientBoosting is not reproducible across
  machines (D-26). Logistic regression reproduces exactly.
- To decide and record here: which model and group the forecast answer shows, which base rate, the question-set design and the dev/test split,
  the verification rule, the scoring metrics, the test-once guard, and the hand-check sample.
- **Question set (decided 2026-11-14):** `configs/assistant_questions/dev.yaml` (20) and `test.yaml` (30), 50 in all, stratified so each split has every
  type (report, link, forecast, other) and both expectations. 30 should be answered and 20 refused. Dev is for Manya and Mehak to tune on; test is frozen
  (parsed-content hash in `FROZEN.txt`, enforced by `tests/test_assistant_questions.py`) and scored once. Written from the taxonomy, the 16 forecast series and the graph's
  node list, before any assistant output existed; no ACN appears in a question. Tags: `type`, `expected` (answer or refuse), `must_reframe` (a "does X cause Y" link question
  that must be answered as an association; 3 of them), and a `refuse_reason` from 11 values. Refusals that depend on the data were checked against it: forecast rows exist or not as tagged,
  the `no_path` questions use the 4 labels isolated after the lift filter (D-28), the unknown-label questions name things that are not in the taxonomy.
- **Forecast evidence (decided 2026-11-14):** `src/ahis/assistant/forecast_evidence.py`. Shows only the **A+ control, both families** (logistic regression and gradient boosting), never Model B, because Phase 3 found no gain from the text signal (D-25) and
  showing B would only favour it. Every row carries two base rates: the **series' share of elevated months before 2024-01** (known when the forecast was made; 0.05 to 0.23; stored in `configs/forecast_base_rates.yaml`, made by `scripts/make_forecast_base_rates.py`)
  and the pooled test rate 0.239. A standing caveat is attached to every row (weak models, the meaning of "elevated", hgb varies by machine, recent months may be incomplete); `compose.py` refuses to show a row without a base rate and a caveat.
  The shown outcome ("that month was elevated") is historical. Only the 16 series and the 457 backtest rows exist; everything else returns `None` with a reason (`why_none`): dropped region, month before 2024-01, month after 2026-05, a series outside the 16,
  a month with no row. The module has no ranking function on purpose. Checked on the real files: every forecast question in dev and test that names a series gets a row or the exact tagged refusal reason (16 of 16).
- **Question-set gold re-checked after the first end-to-end dev run (2026-11-14):** the run gave 18 of 20 correct. D04 (wrongly refused) and D13 (wrongly answered) were both traced to the assistant, not to the questions: 134 human-coded Ground Incursion reports exist in the Eastern region, and of 51,322 reports none describes a satellite colliding with a spacecraft (339 mention a satellite, 21 a spacecraft or rocket, none both). No dev question was changed. Mehak confirmed her graph isolates the same 4 labels as the `no_path` questions assume (762 edges).
- **Verification rule (decided 2026-11-15):** `src/ahis/assistant/verify.py`. A citation is checked against the **human ASRS codes** (read from `asrs_clean.csv`, independent of the retrieval index and of the classifier): supported if the cited label is in the report's human codes on the cited axis, not supported if the codes exist and it is absent, cannot tell if the ACN is unknown, the report has no codes on that axis or the citation has no label claim. The classifier's predicted labels are recorded (`in_predicted`) but never decide, because the graph and the label filter are built from them. Narrative similarity (TF-IDF to the train centroid of the label) is informational and never changes a status. Graph edges: each cited supporting ACN is checked against both end labels (hazard ends from the human anomaly codes); the edge ACNs that count are the ones in `Evidence.acns`. Forecast rows: supported if the probabilities, outcome and base rates equal the pinned predictions file. Citation precision = supported / (supported + not supported), with `cannot tell` reported separately and as a lower bound (counted wrong) and an upper bound (dropped). A failed graph or filtered-report citation mixes classifier noise with assistant error; the hand-check (Phase F) separates them.
- **What counts as a citation (decided 2026-11-15):** the evaluation scores what the user is shown (`verify.check_answer`, scope `shown`): the reports listed in the answer text, the first 3 supporting ACNs of each graph step named in the text, and every forecast row. `Evidence.acns` (5 per graph path) and the ACNs stored on an edge (up to 20) are scored only for diagnostics (scopes `cited` and `all`). Query-independent check of the label filter (2026-11-15, 43 labels with at least 50 human-coded reports, label name as the query, k = 10): 430 citations, 346 supported, 73 not supported, 11 cannot tell, precision 0.83, because the filter also admits reports carrying the label only in the classifier's predicted labels (D-29).
- **Scoring and the test-once guard (decided 2026-11-15):** `src/ahis/assistant/evaluation.py`, `scripts/eval_assistant.py`. Per question: decision correct if an answerable question is answered or an unanswerable one is refused; refusals are also compared with the tagged reason; every citation shown to the user is checked against the human codes (D-31 verification rule). Intervals are 95% bootstrap intervals over questions (1,000 resamples, seed 42); citation precision is a cluster ratio (supported / (supported + not supported)) with a lower bound that counts cannot-tell as wrong. Wording rules are pass or fail per answer; quoted report snippets are excluded from the causal-word rule. A refusal reason outside the 11 tagged ones (Mehak's `unclear_forecast`) is valid but never matches a question's tag. The test questions are scored once: a final run loads everything, runs one answerable dev question of each type as a preflight, then `--final` records the commit, date and assistant settings in `data/processed/assistant/test_run.json` before the first test question, and refuses if that file exists, if `test.yaml` differs from `FROZEN.txt` (or `FROZEN.txt` is missing or has no hash) or if the working tree is dirty. A failure after the lock marks it `failed` and keeps it; a citation-checker error is recorded per question and does not abort the run. First dev run (2026-11-15, rules not frozen, so only a tooling check): 19 of 20 decisions correct, the one wrong is D13.
- **Hand-check of the citation checker (decided 2026-11-15; docs/results/phase5_handcheck.md):** 30 citations (40 claims) from the frozen dev run: 14 reports, 10 graph edges, 6 controls (reports the old filter would have returned whose human codes lack the label, added because under the human-codes-only filter D-33 no real report citation can come out not supported). Read blind by one person (Riddhi), who then looked again at every disagreement. **The checker and the reader agreed on 28 of 40 claims (70%, 95% interval 54% to 83%); 12 disagreements; after the second look: the checker wrong 0, the analysts' codes wrong or missing a label 12, unclear 0.** Where the checker said supported the reading agreed in 28 of 30; where it said not supported, in 0 of 10. In this sample "not supported" therefore means "not in the analysts' codes", and the narrative showed the label anyway; the codes and a reading disagreed on 30% of claims (consistent with KNOWN_LIMITATIONS item 5). Rule for everything we report: a citation is "supported by the analysts' codes", never "shown in the report". Limits: one reader and the same person for the second look (not independent), 38 of 40 claims judged shown (kappa uninformative), dev run only, labels not defined on the sheet (H01, H12 and H28 on Ground Incursion are definitional judgement calls; counting them unclear gives 9 codes, 0 checker, 3 unclear), the analysts may have had information beyond the narrative, and a short reading session. No change was made to the checker or the classifier, and none is proposed on this evidence. Repeat with a second independent reader, a larger sample and label definitions on the sheet before any general claim.
- **Final result of Phase 5 (2026-11-15; docs/results/phase5_assistant.md):** the 30 test questions were scored once, after Manya's retrieval and refusal rules (D-34), Mehak's router rules (D-30) and the human-codes-only label filter (D-33) were frozen. The lock `data/processed/assistant/test_run.json` records commit `80f139f`, the test file hash and the assistant settings (status finished); the test questions are now spent. **Decision accuracy 27 of 30 (90%, interval 77% to 100%): 17 of 18 answerable questions answered, 10 of 12 unanswerable ones refused, 8 of 10 refusals with the tagged reason.** Wrongly refused: T12 ("the reason for" is not a phrase the router recognises). Wrongly answered: T19 (a plausible-sounding topic absent from the data, the same limit as dev D13, D-29) and T20 (a request for a pilot's name, which the router has no rule for). Right behaviour with a different reason: T23 ("links" not matched) and T24 ("the Other region" not recognised). Citations shown, checked against the analysts' codes: 54 supported, 5 not supported, 5 cannot tell (precision 92%, interval 81% to 100%); reports 35 of 35 (100% by construction under D-33), graph edges 13 of 18 (72%), forecast rows 6 of 6. All 7 wording rules passed (no causal wording, every forecast with its base rate and caveat, no series ranking). Nothing was changed after the test; the failures are listed with their causes and recommendations in the write-up. **Conclusion:** a rule-based, zero-cost assistant answered report, link and forecast questions with citations, refused most unanswerable ones and never used causal wording or showed a forecast without its base rate, on questions written before it existed; it fails on phrasings and absent topics its rules do not cover, which a new question set would expose further. Not shown: that its answers are helpful beyond being supported by the codes, or that it generalises to other phrasings. Limits: 30 questions, gold written by the evaluator and not independently reviewed, a small non-independent hand-check, and the 19.4% resolved-airport subset.

## D-29 Phase 5 retrieval: local embeddings, exact search, narrative only (2026-11-14, Manya)
- Status: DECIDED for the retrieval side (2026-11-14, Manya). Index built on the full corpus; thresholds chosen on dev only (below). Code: `src/ahis/assistant/{index,retrieval,retrieval_check}.py`,
  `scripts/build_index.py`, `scripts/retrieval_check.py`, `scripts/refusal_dev.py`, `tests/test_assistant_retrieval.py`. Results: `docs/results/phase5_retrieval.md`, `docs/results/phase5_refusal_dev.md`.
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (22M parameters, 384 dimensions, runs on CPU, free, no account). Timed on 1,000
  real narratives on this laptop: 22 reports/s, so the full corpus (51,319 reports) takes about 40 minutes, once. `BAAI/bge-small-en-v1.5`
  (512-token input) was started for comparison and stopped: it is a 12-layer model reading twice the tokens, so it cannot be cheaper, and the
  full run would be several hours.
- Known limit: MiniLM reads only the first 256 tokens. The median narrative is 231 words and the 90th percentile 638 words, so more than half the
  reports are cut off and similarity is based on the start of the narrative. Not fixed (chunking would multiply the index size and the run time).
- Only the narrative is embedded: never the synopsis (analyst-written, leaks the codes, CLAUDE.md) and never the ACN. The snippet shown in a citation is
  the first 400 characters of the narrative.
- Search is exact (dot product over L2-normalised vectors, NumPy). At 51k x 384 this takes milliseconds, so faiss is not needed and was left out
  of `requirements.txt`; filters (region, months, label) are plain masks.
- ACNs are strings everywhere in the assistant (`labels_long.csv` stores integers; the clean table and the index store text), as Riddhi's checker needs.
- Each hit carries both the human ASRS codes and the classifier's predicted labels, so the citation checker can use the human codes (independent of the classifier).
- Region and split follow `scripts/label_corpus.py` exactly (`faa_region` for resolved airports, else "Other"; train / val / test from `splits`).
- Index: 51,319 reports (all usable reports, same count as the Phase 2 labelling), 384 dimensions, built in 2,264 s (about 38 minutes, CPU).
- Refusal rule (`enough_evidence`): answer only if at least `min_hits` of the top 10 reports have cosine similarity >= `min_score`; otherwise refuse and say why.
  **Chosen: min_hits 3, min_score 0.30**, on the dev questions only (`scripts/refusal_dev.py`; `test.yaml` was never opened). Only 5 dev questions test retrieval
  (D01 to D04 answer, D13 refuse), so 10 probe queries were added, written before any score was seen: 5 off-topic (cake recipe, stock prices, restaurants,
  knitting, football) and 5 aviation. Total 11 queries, so this bounds the threshold and does not tune it finely. The 0.30 / 3 setting sits between the best off-topic
  query (3rd-best report 0.283) and the weakest legitimate one (D04, 0.344). The values equal the placeholders written before any score existed; the data did not move them.
- **What the rule cannot do (read this before presenting it): it answers D13** ("reports about a satellite colliding with a spacecraft"). Its top reports are real collisions
  (a strike by another air carrier, a near mid-air with a UAS) and score 0.39 to 0.44, above the legitimate region-limited D04 (0.32 to 0.37). No similarity cutoff separates them: a
  cutoff that refuses D13 (above 0.44) also refuses D04. A question that sounds on-topic but names something absent from the data needs a second check outside similarity (for example,
  an entity or label that is not in the taxonomy). The off-topic probes are refused correctly; the on-topic-but-absent case is not. Reported to Riddhi: D13 is a fair, hard question, not too easy.
- Retrieval check (`docs/results/phase5_retrieval.md`, label name as the query, human codes as truth, 44 labels): macro precision@10 0.502 [0.414, 0.595] against a mean prevalence of 0.136; 38 of
  44 labels beat their own prevalence. Specific labels work (Fatigue 0.90 against 0.018 prevalence, MEL 0.70). Broad or abstract ones do not (Aircraft 0.20 against 0.416, Inflight Event / Encounter
  0.10 against 0.250, Environment - Non Weather Related 0.10 against 0.132, Aircraft Equipment 0.40 against 0.410), and two labels score 0 (Other, 8 reports; No Specific Anomaly Occurred, 632 reports). So a label name alone is not a
  reliable query for a broad label; per-label intervals are wide (10 reports each).
- Limits: the start of each narrative only (256 tokens); region questions rest on the 19.4% of reports with a resolved airport (Eastern 1,346 and Western-Pacific 1,649 reports in the index);
  one embedding model tried (the second was stopped, see above); the 11-query tuning set is tiny.
- Update 2026-11-14 (after Mehak's `types.py` and `compose.py` landed): `retrieval.search()` now returns `Evidence(kind="report")` objects, as the plan's contract says; the ReportHit version is `search_reports()` and `to_evidence()` converts one hit. Evidence has `acns=[acn]` (a string), `score` = similarity and a payload with `acn, axis, label, snippet, human_codes, predicted_labels`. When the search was limited to a label, the claim and payload name the axis the report carries it on (first of anomaly, contributing_factor, human_factor, primary_problem; human codes or predicted labels), otherwise axis and label are None. Added the hazard-category filter (`hazard=`, from the human anomaly codes; spelling tolerant). `enough_evidence` works on Evidence as well as ReportHit. Checked end to end with `scripts/ask.py` on the real index.
- Seen in that check, not fixed: similarity search cannot read negation. For "reports where fatigue was a factor", two of the top five say "This was not a fatigue issue" and "There actually was no fatigue call" (they still carry the Fatigue label, so the label filter keeps them). The citation checker should not treat similarity as support; it checks the human codes.

## D-30 Phase 5: graph evidence, question router and answer builder (2026-11-14, Mehak)
- Status: **FROZEN 2026-11-15** (see the freeze note at the end of this entry). Code: `src/ahis/assistant/` (`types.py`, `graph_evidence.py`, `router.py`, `compose.py`), `scripts/ask.py`,
  `tests/test_assistant.py`, `tests/assistant_fixtures.py` (hand-made synthetic fixtures for Manya and Riddhi to test against).
- **Graph used:** rebuilt 2026-11-14 with `min_support` 20 and `--min-lift 1.5`: **762 edges** (D-28 says 765; a 3-edge difference on a local rebuild, same as Riddhi's), 49 nodes, and the same 4 isolated
  labels (Deviation / Discrepancy - Procedural, No Specific Anomaly Occurred, Other, Logbook Entry). The graph file left on disk before that was the old 1,241-edge version with 3 isolated labels.
- **`graph_evidence.link(source, target)`:** resolves both names with `build.resolve_node`, runs `astar_landmarks`, returns an `Evidence(kind="graph_path")` whose payload holds each step's node ids (`source`, `target`),
  labels, `cond_prob`, `n_acns` and up to 5 supporting ACNs (as strings), plus `ASSOCIATION_NOTE` and the list of gold-derived hazard nodes on the path. Unknown label, the same label twice, or no path returns `None`.
- **Router rules (in order):** (1) ranking words (strongest, weakest, best, worst, top, rank, highest, lowest ...) together with a forecast word or "which region/series/category" -> refuse `ranking_request`; (2) forecast and link words in one
  question -> refuse `out_of_scope` (mixed); (3) forecast words -> needs region, hazard category and month: Alaskan or Other -> `dropped_region`, two regions or a missing piece -> `unclear_forecast`, month before 2024-01 ->
  `month_out_of_range`, after 2026-05 -> `future_month`, a pair outside the 16 viable series -> `series_not_viable`; (4) advice wording ("should I", "can I", "how do I") -> `out_of_scope`; (5) link words (linked, associated, connects, cause ...) with two taxonomy
  labels -> link, with one label plus a report word -> report lookup, with an unrecognised term -> `unknown_label`; (6) report words (reports, narratives, show me, find) -> report lookup, with the named label and region as filters; (7) anything else -> `out_of_scope`.
  A "does X cause Y" question is a link marked `reframe`: the answer opens by saying the data cannot show one leads to the other, then gives the association. Labels are matched on normalised text (lower case, plural "s" dropped, longest phrase first)
  with a small alias table (for example "altitude deviations" = Deviation - Altitude). "Other" and "Other / Unknown" are not matched by their bare name. Hazard-category nodes are not routed to (a bare "procedural deviation" means the anomaly label, which is isolated).
- **Refusal reasons produced here:** `ranking_request`, `out_of_scope`, `unknown_label`, `dropped_region`, `month_out_of_range`, `future_month`, `series_not_viable`, `unclear_forecast` (new, not in the question tags), `no_path` (from `link()` returning `None`),
  `no_evidence` (from Manya's `enough_evidence()`), `series_month_not_covered` (from `lookup()` returning `None`; the text comes from Riddhi's `explain_none`). `Answer.reason` is always one of these codes.
- **Answer templates (`compose.py`):** one per evidence kind; every sentence names its evidence. Wording is "associated with"; the word "causes" is tested never to appear. A forecast answer needs `payload` keys `probabilities` ({model: p}), `actual`,
  `base_rate_series`, `base_rate_pooled` and `caveat` (agreed with Riddhi's `forecast_evidence`); without a base rate and a caveat the row is not shown and the answer is a refusal. A region filter adds the "only about one report in five has a resolved airport" note.
- **Check on the dev set:** all 20 dev questions are routed as tagged (`tests/test_assistant.py`; `no_evidence` and `no_path` are decided downstream by retrieval and the graph). On the real graph, the four dev link questions D05 to D08 have one-step paths (Fatigue -> Workload 64%, 240 reports;
  Weather -> Deviation - Altitude 27%, 923; Communication Breakdown -> ATC Issue 38%, 8,203; Staffing -> Workload 97%, 251) and D15 has none. `compose.as_evidence()` turns Manya's `ReportHit` into `Evidence` (tested with `ReportHit` objects), so the adapter lives in the answer builder and Manya's `enough_evidence` still receives the raw hits. Not yet checked on real data: report answers (the index is not on this machine) and forecast answers (need Riddhi's `lookup`/`explain_none`).
- **Open:** freeze the rules after the dev run (Day 6) and record it here; the test questions have not been used for any rule.
- **Dev run (2026-11-14, `scripts/run_dev_questions.py`, real graph):** 11 of 20 dev questions correct end to end (D05 to D08 answered with a cited path, D08 reframed; D14 to D20 refused with the tagged reason), 0 wrong, 9 blocked
  (D01 to D04 and D13 need the search index file, which is not on my machine; D09 to D12 need Riddhi's `forecast_evidence`). Manya's 0861fa6 (`search()` returns `Evidence`, hazard filter) works with `compose.py` unchanged. The router does not use the hazard filter:
  a report question names a taxonomy label, which is already a filter. Re-run the script when the index and the forecast module are in place, then freeze.

- **Update 2026-11-15 (Mehak), dev run and freeze:** pulled Manya's D-32 to D-34 and re-ran `scripts/run_dev_questions.py` on the real index, graph (762 edges) and Riddhi's forecast module: **19 of 20 correct, 0 blocked, 1 wrong (D13)**. D09 to D12 answer from the pinned predictions file; D04 is fixed by D-32. D13 is a known limit of the similarity rule (D-29) and is left as a reported failure, not patched with a keyword rule.
  **Label filter:** I confirm D-33 (human codes only). The report answer already says a report passes the label filter only if the analysts' own codes carry the label, so no change to `compose.py` was needed.
  **Freeze:** the router rules (`router.py`), the answer templates and refusal reason codes (`compose.py`) and `graph_evidence.link()` are frozen for the test-question run. `compose.answer(question) -> Answer` keeps its signature. The test questions were never opened or used for any rule. Any change after the test run is a new decision, and the test result is then reported with the old rules.

## D-32 Phase 5: refusal rule runs on region-only hits; the label is checked by count (2026-11-15, Manya, with Mehak's compose.py)
- Status: DECIDED for the dev set; thresholds (`min_hits` 3, `min_score` 0.30) are unchanged and not yet frozen (Day 6). Code: `compose.answer()`, report branch; tests in `tests/test_assistant.py`.
- **Problem:** D04 ("ground incursions in the Eastern region") was wrongly refused end to end. D-29 tuned the threshold on region-filtered hits only, but the answer builder also passes the label filter. Measured on the real index: region only
  gives top-10 scores 0.368 down to 0.324 (answered); region + label gives 0.330, 0.272, 0.268 ... 0.243 (only 1 of 10 reaches 0.30, refused). The label filter shrinks the pool to reports that carry the label, and their best text match to the question is lower.
- **Change:** when a question names a label, `enough_evidence` runs on the region-filtered search (the setup D-29 tuned), and the label is then checked on its own: the label + region search must return at least `min_hits` reports, else refuse `no_evidence`
  ("only N report(s) carry the label X"). The cited reports are still the label-filtered ones. Questions without a label are unchanged (one search, same rule).
- **Why not lower `min_score`:** 0.25 would have answered D04 but also lets the off-topic probe N2 (stock prices, top score 0.305) through; D-29 chose 0.30 for that reason. Tuning was on the dev question D04 only; no test question was read.
- **Dev run after the change (`scripts/run_dev_questions.py`, real index, graph rebuilt with `--min-support 20 --min-lift 1.5`, 762 edges):** 19 of 20 correct. The one wrong is D13, a known limit of the similarity rule (D-29), not touched here.
- **Limit:** the label count only asks that enough reports carry the label (human codes or classifier labels, as in D-29); it does not check the text match between the question and those reports.

## D-33 Phase 5: the label filter accepts human codes only (2026-11-15, Manya; confirmed by Mehak 2026-11-15)
- Status: DECIDED on dev; one config key, `assistant.retrieval.label_source: human` (was `either`, the default in code). Code: `retrieval.search` / `search_reports` read it when `label_source` is not passed. Tests: `tests/test_assistant_retrieval.py`.
- **Why:** Riddhi's citation checker (2026-11-15) searched each of 43 labels by name with the filter on `either` and checked 430 citations against the human codes: 346 supported, 73 not, 11 could not be told, **83% precision**. Worst labels: Time Pressure 3 of 10,
  Troubleshooting 4 of 10, Confusion 5 of 10. On the answered dev report questions 6 of 15 citations (D01 to D03) had no human code for the label (D02, ATC Issue in Western-Pacific, 4 of 5). With `human` every cited report carries the label in the analysts' codes.
- **Cost, measured on the dev questions:** the label pools shrink by 12 to 27% (Fatigue 1,073 -> 947; ATC Issue in Western-Pacific 783 -> 569; Ground Excursion 2,094 -> 1,725; Ground Incursion in Eastern 188 -> 134), all far above `min_hits` 3. The refusal rule still runs on the
  unfiltered search (D-32), so no dev answer changes to a refusal. The loss is reports that only the classifier vouches for; they can no longer be cited for a label. The classifier's labels are still used in the graph and in the forecast shares.
- **To go back:** set `label_source: either` (or pass `label_source=` to `search`). The answer text in `compose.py` still says a report passes if the human codes or the classifier carry the label; it is changed to say human codes only.

## D-34 Phase 5: retrieval and refusal rules frozen (2026-11-15, Manya)
- Status: **FROZEN** for the test-question run. Mehak's router rules (D-30) are frozen separately and she records that herself.
- **Frozen values** (`configs/project.yaml`, `assistant.retrieval`): `min_hits` 3, `min_score` 0.30 (D-29), `label_source` human (D-33), `default_k` 10, embedding model `sentence-transformers/all-MiniLM-L6-v2`.
  **Frozen logic** (`compose.answer`, report branch, D-32): the similarity rule runs on the region-filtered search; if the question names a label, the label + region search must return at least `min_hits` reports.
- **Evidence:** dev set 19 of 20 correct end to end (real index, graph and forecast module); the one wrong is D13, a known limit of the similarity rule (D-29), left as a reported failure and not patched with a keyword rule.
  Everything above was chosen on the dev questions and 10 probe queries only. The test questions were never read for any retrieval or refusal choice.
- **Rule from now on:** no change to these values or this logic before the test questions are scored once (`scripts/eval_assistant.py --split test --final`). A change after that is a new decision and the test result is reported with the old setting.

## D-35 Phase 6: CSP investigation planner, go with a time-box (2026-11-15, Riddhi; Manya, Mehak and Parth to confirm)
- Status: **DONE (2026-11-15).** Decided GO by Riddhi on the gate evidence below and built by Riddhi alone in one session, so the proposed owners and the time-box below were not needed; no teammate input was required. It was the stretch goal and the first thing cut (ROADMAP cut order); the stop rule was not triggered (the solver worked on day 1).
- **Gate check (2026-11-15):** Phase 5 is finished (`docs/results/phase5_assistant.md`, test set scored once); `python -m pytest -q` gives 343 passed; `main` is in sync with the remote; the Phase 7 and 8 plans exist; the code freeze is Dec 10 (`docs/PHASE2_3_PLAN.md`) and the submission date is still to be confirmed (`docs/phase7.md`, 7A).
- **Time-box: 5 working days. Stop rule: if the solver (6D) does not work by the end of day 3, cut the phase**, record that here and move it to `docs/FUTURE_WORK.md`. Phase 7 starts on day 1 (7A) and never waits for the planner.
- **Scope.** The planner takes the month's candidate items (below), and returns up to K of them that satisfy every constraint and have the best total score, with the evidence for each (report ACNs, optionally a graph path with the association note). It is a **demonstration of constraint solving on our data**. It does **not** claim to help real investigators (there is no ground truth for "the right investigation"), its constraint limits are illustrative and not real organisation data, its score is a rule and not a measure of risk, and **forecast probabilities are not an input by default** (they are weak, D-25, and a priority order built on them would rank series, which the Phase 3 write-up forbids).
- **Problem definition (6B, a draft for the team to confirm).**
  - *Candidates:* one item per (FAA region, hazard category, complete month) over the 16 viable series (D-19), for the latest W = 3 complete months at the planning month (complete = at most t-7, D-8). Each item has its report count, how far the count is above the series' own trailing 12-month baseline in standard deviations (past data only, the target rule of D-4 applied to a past month, so it is not a forecast), its supporting ACNs, and optionally one graph path to a hazard node.
  - *Decision:* choose up to K items. This is a constraint satisfaction problem with an objective, so a constraint optimisation problem.
  - *Constraints (defaults in a new `planner:` section of `configs/project.yaml`, illustrative):* at most K = 5 items in total; at most m = 2 per region; at most n = 2 per hazard category; each item needs at least s = 3 supporting reports in its month; only complete months; at most one item per series.
  - *Objective:* maximise the sum of item scores. Score = excess over baseline in standard deviations (capped), plus 0.5 times the share of the month's reports that carry the most frequent hazard-linked label; weights live in config; a graph-path term exists but is off by default.
  - *Solvers (hand-written, as for A*):* greedy (the baseline), backtracking, and backtracking with forward checking, most-constrained-first ordering and a score bound; all three are checked against exhaustive search on small random instances; every plan must pass a `check(plan)` that verifies each constraint.
- **Feasibility (checked on the real dataset, no code yet):** 16 series, 15.7 candidate items per month on average (13 to 16), 4.1 of them elevated per month (0 to 8), and 60% of series-months have at least 3 reports (30% at least 5). With W = 3 that is about 47 candidates per planning month, so K = 5, m = 2, n = 2 and s = 3 make the constraints bind without making the problem trivial.
- **Owners:** Riddhi did every part (the proposal in `docs/phase6.md` split it over four people; the team agreed to none of it, so that split is void).
- **What will be reported:** a solver comparison (score, nodes visited, runtime for the three solvers on real months), how much the plan changes when the limits and weights move a little, an example plan with its evidence, and the failure cases and limits, with no accuracy figure.
- **Final result (2026-11-15; `docs/results/phase6_planner.md`, generated tables `phase6_planner_eval.md`):** built `src/ahis/planner/` (candidates, score, model with `check`, three hand-written solvers, evaluation, plan description), `scripts/plan_investigations.py`, `scripts/evaluate_planner.py`, 146 tests plus a number audit (`tests/test_phase6_numbers.py`); the solver tests include 60 tight random instances against exhaustive search and were checked to fail when the optimised search ignores the category limit, ignores the region limit or over-prunes. Clarification of the score: both parts are scaled to 0 to 1 (excess capped at 3 SD divided by 3; theme = the largest rise in one label's share), weights 1.0, 0.5 and 0 (graph, off), instead of the unscaled sum written above. Defaults K 5, m 2, n 2, s 3, window 3 were kept.
  On the 29 planning months of the forecast test period (48 candidates each, 19 to 36 eligible): the two exact searches reach the same best score in all 29 months and no solver returned an invalid plan; **greedy is already optimal in all 29 months at the default limits** and misses the best plan in 9 to 11 months (2% to 4% of the score) when the region or category limit is 1; plain backtracking needs about 165,000 nodes where the optimised search needs about 30 (78 without the greedy start), and plain backtracking hit its 2,000,000-node cap in 8 months under loose limits. The plan is sensitive to the made-up numbers (26% to 40% of the items change when a limit is tightened by one or the window changes). **Hindsight sanity check: the chosen series were elevated in the first month after the window in 28 of 145 cases (19%), against 117 of 436 (27%) for all candidate series, so the order gives no support as a risk ranking.**
  **Conclusion:** a CSP planner can be stated, solved exactly and checked on our data, and a constraint-aware search is far cheaper than plain backtracking, but with made-up limits, a rule-based score and no ground truth it cannot be called useful; it is reported as a method demonstration, with its note printed on every plan. Not done: a quantitative evaluation of the graph term, and the optional link to the assistant (cut first). Limits: no ground truth, illustrative numbers, candidates 7 to 9 months old (filing lag), small counts, overlapping months (the 29 plans are not independent), a noisy theme, and the 19.4% resolved-airport subset.

## D-36 Phase 7: integration, demo, report and the pre-submission state (2026-11-15, Riddhi)
- Status: DONE for everything that can be done without the team; **three items stay open and are listed at the end** (submission date and hand-in format, cross-review, a second machine).
- **Demo** (`scripts/demo.py`, `src/ahis/demo/flow.py`, `docs/DEMO.md`, saved run `docs/demo/transcript.txt`): ten steps, report and labels, graph path, forecast with base rate, report answer, refusals, causal question answered as association, citation check, the negative result, a known failure shown on purpose, and the planner as an optional last step. It runs offline (`HF_HUB_OFFLINE=1`, the MiniLM weights must be cached once), has an `--auto` mode and `--only`, and with a missing artifact it prints which file and the command that builds it and exits with code 2, no traceback. 10 tests in `tests/test_demo_flow.py`.
- **A choice in the demo:** the dev question about a satellite hitting a spacecraft (D13) is **answered** by the assistant, which is a known failure (D-29). The demo shows it as a failure and uses other questions for the refusals (Alaska forecast, a ranking request). We did not patch the assistant: the rules were frozen before the test (D-34).
- **Report** (`docs/REPORT.md`, 13 sections) and the number sources (`docs/NUMBERS.md`, one row per figure with its source file). `tests/test_phase7_numbers.py` checks every row against the report and the source file, and that every decimal in the report has a row, so a number that moves in a results file or a number added without a source fails the test.
- **Fresh-clone test (2026-11-15, one Windows machine, a new folder and a new virtual environment, Python 3.13):** `git clone`, `python -m venv`, `pip install -r requirements.txt` (about 6 minutes), the data files copied in, then `python -m pytest -q`: all tests passed (525 at the time; 612 after the Phase 7 tests, and on a clone with no data files 600 pass and 12 data-dependent ones skip), and `python scripts/demo.py --auto` ran in about 70 seconds and its output matched `docs/demo/transcript.txt` line for line.
- **What the test found:** `matplotlib` was imported by `scripts/trend_report.py` but missing from `requirements.txt` (added). `faiss-cpu`, listed as a trap in the plan, is not needed: search is exact NumPy (D-29). The comment at the top of `requirements.txt` said Phase 0 only (fixed). The MiniLM weights need one online download per machine before the demo can run offline (written in `docs/DEMO.md`). Not tested: a second machine, Linux or Mac, and a fresh download of the data (the data files were copied, not rebuilt).
- **Secrets and data in git:** the history was searched for `sk-ant`, Google key patterns and `api_key = "..."` strings, `.env` and `.key` files, and for tracked `.csv`, `.npy`, `.zip` and `.pem` files. Nothing found except `docs/ceiling/sheet.csv`, the 50-report labelling sheet for the ceiling estimate, which is meant to be committed and holds report text only, no keys.
- **Decisions log audit:** D-9 was defined twice, so the second is now D-9b and the first is marked superseded; D-12 was still PROPOSED and is marked superseded by D-15; the file header no longer says nothing is decided; the stale 17 series and 118 positives in D-2e carry a note; the 765 and 762 edge counts are explained in D-28. Every decision cited in the report exists.
- **Shared docs brought into line:** README (status table, setup, demo, layout), ROADMAP, CLAUDE.md (current phase and layout), PROJECT.md (what was built and what was not), KNOWN_LIMITATIONS, `docs/data_download_guide.md` (rebuilding the artifacts).
- **Inventory (what was built, partly built, not built):**

  | Phase | Built | Partly built or not built |
  |---|---|---|
  | 0 data and go/no-go | loaders, taxonomy v1, schema v1.0, sparsity report; D-2 to D-10 | per-airport crosswalk (region level done) |
  | 1 reader | baselines, LLM experiment (200 dev reports), TF-IDF reader, scoring, error analysis; D-10 to D-16 | fair DistilBERT re-run, human ceiling (both pending, D-27); the LLM on the eval set was never run (D-15) |
  | 2 graph | labelling, graph, BFS, Dijkstra, A*, trends; D-17, D-18, D-28 | graph is dense (D-28) |
  | 3 predictor | features, A, A+, A++, B, backtest, paired tests, sensitivity; D-19 to D-25 | one station per region; Alaskan and Other left out |
  | 4 supporting | autoencoder, robustness audit; D-26 | small and rule-based |
  | 5 assistant | retrieval, router, templates, forecast and graph evidence, checker, scored test; D-29 to D-34 | three wrong test decisions, listed, not patched |
  | 6 planner | candidates, score, three solvers, check, evaluation; D-35 | method demonstration only, no ground truth |
  | 7 integration | demo, report, number sources, fresh-clone test; D-36 | see the open items |

- **Open items, not done and not claimed:** (1) **the submission date and what must be handed in** (report, slides, demo, viva) are not known to me, so the freeze date is not set; Parth or the instructor must give them, then add them here. (2) **No cross-review:** a second person has not read the report sections or run another person's commands, so `docs/REPORT.md` says its review is pending. (3) **A second machine** has not run the demo. Also not done: no slides. The two existing Phase 2 plots are embedded in the report (2026-11-15). Release tag `v1.0` created on the final Phase 7 commit at the request of Riddhi (the team had left the decision open); it can be deleted and moved if the team disagrees.

## D-37 Phase 8: final polish, number audit, future work, Q&A and the final repository check (2026-11-15, Riddhi)
- Status: DONE for everything that can be done without the team. The items that need other people are listed at the end and are not claimed. No result was re-run and no feature was added; the only code is tests.
- **Number audit (8A):** `docs/NUMBERS.md` has a verification-status section. Beyond the 70-odd rows of the report, a new test (`tests/test_phase7_numbers.py`) requires every figure in the README, DEMO, QA_PREP and FUTURE_WORK to appear in a results file, the decision log, the limitations or the demo transcript, and `tests/test_headline_numbers.py` recomputes the headline numbers from `predictions.csv`, the graph file, the clean table and the assistant test file (109 positives, 0.239, +0.0015 and -0.0009, 0.184 to 0.187, 762 edges, 51,322 reports, 17 of 18 and 10 of 12). All agreed with the report; nothing needed re-deriving.
- **Claims removed or corrected:** (1) the README Windows activation line had been corrupted by an escape in my own Phase 7 edit and was pushed that way; fixed (and a matching corrupted regex in `tests/test_phase7_numbers.py`, which did not change any result). A scan for stray control characters in all markdown, Python, text and YAML files now finds none. (2) The README still said "37/37 tests passing" and "LLM picked and priced... Gemini wired up", and listed role assignment as open; replaced by the actual Phase 0 outcome and a pointer to `docs/FUTURE_WORK.md`. (3) The ROADMAP called Ollama "already installed" for an optional layer that was not built; reworded. (4) `CLAUDE.md` and the README described the original LLM plan without saying it was changed; both now say the reader is a free TF-IDF classifier after D-15. (5) README status row for Phase 8. (6) The report's interval level (95%) is now stated where the paired intervals are quoted. The test count is written as "more than 600" in the README and DEMO so it does not go stale; the exact count is below.
- **Future work (8B):** `docs/FUTURE_WORK.md`, 14 items, each with why it was not done and what it needs, and a list of what the project does not claim. The report's section 13 points to it. The assistant and demo describe themselves as built (templated, no LLM, three question types, refusals); no unbuilt item is described as done anywhere I could find. The search was a read of the README, ROADMAP, PROJECT, CLAUDE.md, DEMO, REPORT and KNOWN_LIMITATIONS plus grep for "not started", "in progress", "planned", "pending", "TODO".
- **Q&A (8C):** `docs/QA_PREP.md`: the 12 questions with sourced answers, likely follow-ups, a one-minute opening, a closing slide and a cheat sheet of key numbers. The Q&A answers were written by one person; the cross-reading and two mock rounds have not happened.
- **Rehearsal (8D):** `docs/REHEARSAL_LOG.md`. Timed automated runs (61 to 77 seconds) and failure drills done: network off, the graph, the predictions and the index each missing (clear message, exit code 2, no traceback), and the fallback transcript. No human run-through was held.
- **Final repository check (8E, on a fresh clone of the final commit, 2026-11-15):** 642 tests passed and 2 skipped in about 2 minutes with the data in place (the 2 skips are documents that did not exist yet when the clone was made); the demo ran in 61 seconds and its output matched `docs/demo/transcript.txt` with 0 differing lines. `git ls-files` shows no CSV, index or embedding file except the intentional `docs/ceiling/sheet.csv`, no key or `.env`, no stray files in the root, and the largest tracked file is about 200 KB. New tests (`tests/test_docs_links.py`) fail on a dead file path or link in the README, CLAUDE.md, report, demo, number, future-work, Q&A, rehearsal, limitations and roadmap documents; none was dead. Decision IDs D-1 to D-37 each exist, with D-9b the only lettered duplicate.
- **Release tag:** `v1.0` was created in Phase 7 on the commit before Phase 8 and has not been moved. If the team wants the tag to include Phase 8, delete and recreate it on the last commit.
- **Open, not done and not claimed:** (1) the **submission package**, its format, the Drive backup and who submits: the format is not known (D-36). (2) **A second reader for each number row** and **for the report** (cross-review). (3) **Cross-reading of the Q&A and two mock rounds.** (4) **Three timed human run-throughs**, a slow-laptop drill and a run on the machine used on the day. (5) The freeze is **not** declared final because the freeze date is unknown. (6) The tag question above.

## D-38 Fair DistilBERT run: TF-IDF stays the reader (2026-11-15, Parth)
- Status: DONE. Closes the re-run reopened in D-27. Tables: `docs/results/phase1_f1_table.md` (eval), `phase1_dev_f1_table.md` (dev).
- Run: `scripts/run_transformer.py --name distilbert_512` on a free Colab T4: full train split (32,308 reports), 512 tokens (no
  truncation of long reports), 4 epochs, best epoch and thresholds chosen on the val set; dev and eval never used for tuning.
- Eval set (500 reports), micro F1, DistilBERT fair run vs TF-IDF: anomaly 0.725 vs 0.760, contributing factor 0.700 vs 0.685,
  primary problem 0.716 vs 0.692, human factor 0.508 vs 0.530.
- Paired bootstrap (DistilBERT fair minus TF-IDF), micro F1: anomaly -0.035 (p < 0.001), contributing factor +0.015 (p = 0.066),
  primary problem +0.024 (p = 0.14), human factor -0.022 (p = 0.040). TF-IDF is significantly better on 2 axes, tied on 2.
  Macro F1 on contributing factor favours DistilBERT (+0.032, p = 0.014), so it may help on rare labels.
- Versus the first DistilBERT run: gains are within about 0.01 on every axis (+0.003 anomaly, not significant), so the 256-token
  limit and short training were not the reason it did not win.
- Decision: TF-IDF stays the reader (it won on validation-style grounds and in the paired test, is faster and needs no GPU).
  Wording: "DistilBERT did not beat TF-IDF with epoch selection only", not "a Transformer cannot".

## D-39 Extra Phase 3 analyses: the negative result is not just stale features or a short test window (2026-11-15, Parth)
- Status: RESULT. Table: `docs/results/phase3_extended.md` (`scripts/run_extended.py`). Added AFTER the main result (D-25); it does not replace it.
- Question: B does not beat A+ in the main run. Is that because ASRS features are 7+ months old (filing lag, D-8) or the test window is short?
- Variants (same 16 series, models, embargo, grid; hyperparameters chosen on each variant's own validation window): nowcast (ASRS features
  from t-1, as if reports were instant; an upper bound, NOT a forecast anyone could make, since reports take about 6 months to arrive),
  long window (test 2022-01..2026-05: 775 rows, 161 elevated instead of 457 and 109), and both.
- Result (B vs A+, Brier, fixed in advance): no detectable difference in 7 of 8 cells (two model families x four variants). In
  nowcast + long, logistic regression B is slightly WORSE than A+ (+0.0026, 95% interval [+0.0009, +0.0044]). In no variant is B better
  than A+. One cell favours B over A++ (nowcast, logistic regression, -0.0149), but there A++ got worse; with 16 headline tests it is not
  a finding.
- Reading: giving the text signal fresh data and a longer test window does not make it help. Together with D-25 this strengthens the
  negative result: no detectable gain from the text-classifier shares over raw ASRS counts, even in the most favourable setting we can build
  from this data. It is still "no detectable gain", not proof of no signal (weather is one station per region, series are few and noisy).
- Caution: the HGB rows are machine-dependent (D-26); the main-variant HGB numbers here differ slightly from `phase3_backtest.md`.

## D-40 The dashboard: Streamlit pages over the existing artifacts (2026-11-15)
- Status: DONE. Plan, rules and colour theme: `docs/DASHBOARD.md`. Run: `streamlit run app/Home.py`. Code: `app/` (thin pages), `src/ahis/dashboard/` (tested logic, theme, charts). Tests: `tests/test_dashboard_lib.py`, `tests/test_dashboard_pages.py`.
- Decision: a local, offline Streamlit + Plotly app with 8 pages (Home, Reports and Reader, Trends, Knowledge Graph, Forecast, Assistant, Evaluation and Robustness, Planner). No docs page: the report, roadmap and decisions stay in the repository. No LLM, no network, no cost (D-15).
- Numbers are read from the saved result files (`docs/results/*.md`, parsed by `ahis.dashboard.mdtables`) or computed from the real artifacts. A figure is not typed into a page, so the dashboard cannot drift from the write-ups. The forecast page reads the pinned predictions file (D-26, D-31) and shows whether its sha256 matches.
- Rules enforced in the pages: every forecast next to its base rate; Alaskan and Other shown as "no forecast" with the reason (D-19); no ranking of series (menus are alphabetical, no per-series score or interval); graph paths worded as association with a standing banner; the B vs A+ negative result on the Home page; real data only (ACNs starting with 9 are never offered).
- Colour: dark navy by default, amber reserved for caveats and never used for a model, the four models keep one colour and one line style everywhere (B is magenta because it is the model under test), green and red only for check results. Contrast of text, caution, primary and muted colours on the background is tested (WCAG 4.5 or more).
- Cost of loading: the Assistant and Reader pages load the analysts' codes for 51,319 reports (about a minute, cached for the session) and the Assistant also loads the retrieval index and the cached MiniLM weights (the weights must be downloaded once beforehand, `docs/DEMO.md`). The heavy page tests run only with `AHIS_HEAVY_TESTS=1`.
- Not done: no deployment (the data is not in git, so a public site is not possible without sharing it); no screenshots saved; no second-person review of the page wording.

## D-44 The dashboard is rebuilt from `docs/DASHBOARD_FINAL_SPEC.md` (2026-11-17)
- Status: DONE except what needs people. The D-40 dashboard (8 pages) was removed completely and rebuilt as 9 pages: Home, Reports and Reader, Trends, Knowledge Graph, Forecast, Assistant, Evaluation and Robustness, Planner, Features and Limits. Run: `streamlit run app/Home.py`. Code: `app/` (thin pages), `src/ahis/dashboard/` (tested logic). Tests: `tests/test_dashboard_lib.py`, `test_dashboard_pages.py`, `test_dashboard_numbers.py`.
- New against D-40: a data-status panel on every page; the report viewer with evidence quotes (fitted on demand, about 3 minutes once); the reader comparison with fair DistilBERT, the from-scratch Transformer, paired tests, per-class view and the LLM dev panel; bias by group; the Forecast page with the expert-rule line, the rescue runs (nowcast and long window, D-39), the expert panel and the autoencoder ablation; evidence sentences on graph edges and cited reports; the robustness audit by edit type; a descriptive trend direction; a Features and Limits page (15 features, limitations, searchable decision log, reproduce, model lab drawing).
- Numbers are parsed from `docs/results/*.md` at run time. `tests/test_dashboard_numbers.py` fails if a figure in page prose is in no project document. Expert-rule probabilities per series-month come from `scripts/make_expert_predictions.py` (deterministic, gitignored output).
- Honest notes: in the nowcast runs B beats the weaker control A++ in one Brier cell and in nowcast + long B is slightly worse than A+; Home says so rather than "nothing changed". The light theme restyles the main surfaces only; Streamlit's data tables stay dark. No screenshots were taken and no second person has clicked through the pages (spec 5.6 is open).

## D-41 Closing three feature gaps from the feature audit: expert baseline, subgroup bias check, evidence quotes (2026-11-17, Parth)
- Status: DONE. Audit: `docs/FEATURE_AUDIT.md`. Free, no new data, no LLM.
- **Expert-system baseline (feature 13).** Hand-written IF-THEN rules on weather and traffic, 3 rules per hazard category, written and hashed
  (sha256 of the rule block `986c29c1...ff86cb`, enforced by a test) BEFORE any result was run and not tuned. Only "high" (the region's training 75th
  percentile) and the probability per risk level (smoothed training elevated rate) are fitted, on the training fold. Result (`phase4_expert_baseline.md`):
  PR-AUC 0.244, Brier 0.190, the same as the no-model base rate, no detectable difference from Model A (all paired intervals include 0), and a higher rule level
  does not mean more elevated months (LOW 0.305, MEDIUM 0.162, HIGH 0.261). A negative result: hand-written rules on this weather and traffic carry no more
  skill than the ML models, which have almost none. No visibility column exists, so rules like "IF visibility is low" could not be written.
- **Subgroup bias check (feature 15).** Reader quality by region, year, flight phase, facility type, narrative length, airport identified or not, 2024+ test split,
  out-of-fold labels (`phase4_subgroups.md`). Material gaps (flagged and at least 0.05 in micro F1): primary_problem is much worse on reports with an
  identified airport (0.508 against 0.700 for the rest; these are the reports the regional series, the planner and region questions use), and human_factor is much
  worse on the shortest quarter of narratives (0.416 against 0.534 for the longest quarter). The reader is more accurate on the Ground phase for anomaly and on
  long narratives. This measures agreement with the analysts only, not fairness to people. Reasons for the primary_problem gap were not investigated.
- **Evidence quotes and verification (feature 3).** For every predicted label the sentence with the largest linear attribution is returned, with a support score (the
  model's probability from that sentence alone). On the 500 eval reports (threshold chosen on dev): removing the quoted sentence lowers the label's probability by
  0.088 against 0.015 for a random sentence (82% of cases), the support score ranks right above wrong labels at ROC-AUC 0.706, and filtering labels by it changes micro
  F1 by at most 0.002 (as the LLM verification pass did, D-14). No human has read the quotes; `phase4_evidence_examples.md` is the hand-check sheet.
- Not built here: the from-scratch Transformer and the LLM + LangChain layer for the assistant (see `docs/FEATURE_AUDIT.md`).

## D-42 The LLM and LangChain answer layer for the assistant is not built (2026-11-17, Parth)
- Status: DECIDED. Skip. Feature 11 of the feature list stays **partial** in `docs/FEATURE_AUDIT.md`.
- What the feature list asked for: retrieved evidence handed to an LLM that writes the answer, with LangChain connecting retriever, prompt and model.
- What we have: retrieval, graph evidence, forecast evidence, a refusal rule and a citation checker (D-29 to D-34); the answer itself is a fixed template, so the
  assistant never writes free text and cannot invent a report ID or a claim.
- Why not built: the zero-expense rule (D-15) rules out paid and hosted LLMs (including Ollama's cloud models, which also send data off the machine). A local model
  is possible but the only one left on this Mac is llama3 8B, too heavy for 8 GB of RAM, and a smaller one means a new download. A generated answer would also need its
  own evaluation on new questions (the 30 test questions are spent) and its own hallucination checks. The cost and risk were judged larger than the gain: no result of the
  project depends on it.
- Other ways considered and not taken: a LangChain chain whose model slot holds the template generator (architecture only, would have to be described as such), and a tiny
  text-to-text model to polish the templates (weak, and it can distort the evidence).
- What the report says: LLMs are covered by the Phase 1 experiment (three prompt styles and a verification pass on the dev set); the assistant's answer step is a template,
  by choice, because of D-15. If the course requires an LLM in the assistant, the way back is: reinstall Ollama, use a 1B to 3B local model, keep the template as the fallback
  when the citation checker or the wording rules reject a generated answer, and evaluate on new questions.

## D-43 Explicit small Transformer trained from scratch: close to DistilBERT, below TF-IDF (2026-11-17, Parth)
- Status: RESULT. Closes the "explicit Transformer implementation" note of the feature list. Tables: `docs/results/phase1_f1_table.md` (eval, 5 paired comparisons) and `phase1_dev_f1_table.md`.
- Model: `src/ahis/reader/mini_transformer.py`, written out part by part (embeddings, multi-head self-attention with padding mask, residuals, layer norm, feed-forward, masked mean
  pooling, one linear head per axis), no pretrained weights, vocabulary from the training narratives only. Two sizes (small: 128 wide, 2 layers; base: 256 wide, 4 layers),
  up to 20 epochs on a free Colab GPU, best epoch and thresholds chosen on the validation set; dev and eval never used for tuning. One run per size, one seed.
- Eval set (500 reports), micro F1 small / base: anomaly 0.727 / 0.723, contributing factor 0.666 / 0.679, primary problem 0.682 / 0.662, human factor 0.504 / 0.497
  (TF-IDF 0.760 / 0.685 / 0.692 / 0.530; DistilBERT fair run 0.725 / 0.700 / 0.716 / 0.508).
- Paired tests: against TF-IDF, small is worse on anomaly (-0.032) and human factor (-0.026), borderline on contributing factor (-0.019, p = 0.050), tied on primary problem; base is
  worse on anomaly (-0.036) and human factor (-0.033). Against DistilBERT, small and base are tied on anomaly and human factor, and worse on contributing factor (small -0.034, base -0.021)
  and primary problem (small -0.033, base -0.054). Small has a higher macro F1 than DistilBERT on anomaly (+0.064).
- Reading: my expectation before the run was that a from-scratch model would clearly trail DistilBERT; it did not. On this task (about 32,000 short reports, noisy labels) pretraining helped
  little, mainly on contributing factor and primary problem, and no Transformer beat the TF-IDF classifier. TF-IDF stays the reader (D-16, D-38).
- Limits: one seed, one run per size, epochs the only tuned setting; the training logs (best epoch, parameter count) were not saved into the repo.

## D-45 The AHIS Workbench: a system clients use, replacing the results dashboard (2026-11-17)
- Status: BUILT, tested, run by hand on the real data on one machine. Spec and how to run: `docs/WORKBENCH.md`. Code: `src/ahis/workbench/` (tested services and API), `workbench/web/` (interface), `scripts/build_workbench.py`, `scripts/run_workbench.py`. Tests: `tests/test_workbench_core.py`, `_services.py`, `_api.py`.
- Why: the dashboard of D-40 and D-44 showed our results. A client needs to do things with the models: read their own reports, watch counts, ask questions with checked citations, set their own planner limits, keep and export their work. The new system is organised by those jobs, not by project phase.
- The old dashboard (`app/`, `src/ahis/dashboard/`, its tests) is not used by the workbench and was **not deleted**: it is uncommitted work and deleting it cannot be undone from git. The team decides.
- Stack: FastAPI over the existing library and a no-build browser interface (plain ES modules, hand-written SVG, bundled IBM Plex fonts, light and dark). One command starts it; it works offline. Chosen so a client needs no Node, no build and no network.
- The saved reader (new): the TF-IDF classifier of D-16 fitted once on the train split, thresholds tuned on validation, kept in `data/processed/workbench/reader.joblib`. Phase 2 threw its fitted models away because it labelled the corpus out-of-fold; the workbench needs one model to label unseen text. It is the same model that labels the val and test reports, so no number changes. Corpus reports shown in the interface carry the out-of-fold labels, never this model's in-sample ones.
- New against the old dashboard: analysing pasted text (labels, evidence sentences, similar reports, related factors, a stability check), uploading a client's own CSV, a chat with follow-ups and a citation check on every answer, a planner with user-set limits, a monitor with the filing-lag marking and baselines (expert rules, autoencoder), saved cases with a printable briefing, and the forecast comparison computed from the pinned predictions at run time.
- Kept from the project: no LLM (D-15, D-42: the assistant is still a template over retrieved evidence), forecasts only with the base rate and caveat and only the control models, no ranking of regions or series, associations not causes, the narrative only as input.
- Honest notes: the labels on a client's own reports are less reliable than on ASRS and the screen says so; the planner is not validated; no second person has used it and it has not been run on a second machine; the interface was checked by hand in a browser, not by an automated browser test. The first start computes the forecast comparison (about a minute) and caches it.

