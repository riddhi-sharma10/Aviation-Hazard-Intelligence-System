# Taxonomy v1 (FROZEN 2026-10-19 - see docs/decisions.md D-7b)

The machine-readable version is `configs/taxonomy_v1.yaml`. That file is the source of truth; this page explains it.

## Why these axes
The LLM tags each report on four axes. Each one matches a human-coded ASRS field, so we can score the LLM against
the analysts' labels (gold labels, decision D-2).

| Axis | ASRS field | Labels |
|---|---|---|
| anomaly | Events > Anomaly (main category) | 15 |
| contributing_factor | Assessments > Contributing Factors / Situations | 17 |
| primary_problem | Assessments > Primary Problem | 18 |
| human_factor | Human Factors | 12 |

## Matching real values to labels
Real ASRS values are often longer than the label (for example "Deviation - Altitude Excursion From Assigned Altitude").
`taxonomy.canonicalize()` lower-cases, unifies dashes, ignores spacing around `/` and `-`, and picks the longest label
contained in the raw value. Values that match nothing are dropped from the canonical set, so check the value-counts
report to see how many were dropped.

## Hazard categories (forecasting targets)
Eight candidates are defined by substring patterns over the Anomaly field (a report can fall in several). We keep only
the 3-5 with enough volume after the sparsity report.

## Known gaps to close before freezing
- "Aircraft" was added to contributing_factor and "Human Factors" to primary_problem because real records show them; the
  official list may be incomplete or our source may be. Confirm from real value counts.
- "Callback" was left out of human_factor because it is a coding-form field, not a human factor. Confirm.
- Label lists were read from the April 2024 taxonomy sheet. Later editions may differ.

## Hazard categories added from the real pilot pull (2026-10-13)
A 2-month real ASRS pull (Jan-Feb 2018, 944 ACNs) showed four frequent anomaly values with no matching
hazard_category, so these were added to `configs/taxonomy_v1.yaml`:
- `cftt_cfit` - CFTT/CFIT, 81/944 (8.6%) in the sample. Large and serious; was previously silently uncategorized.
- `smoke_fire_fumes` - Smoke/Fire/Fumes/Odor, 37/944.
- `fuel_issue` - in-flight fuel issues, 35/944.
- `wake_vortex` - wake vortex encounters, 10/944.
Re-check these volumes once the full 2018-2025 range is pulled - a 2-month sample can over- or under-represent
seasonal or rare categories.

## How to freeze
1. Run the loader on the full export.
2. Open `data/interim/asrs_clean_value_counts.md`.
3. Add missing frequent values, remove labels that never occur, change `status: DRAFT` to `status: FROZEN`,
   and record the date in `docs/decisions.md`.
4. After freezing, changing a label means re-running extraction, so do it deliberately.
