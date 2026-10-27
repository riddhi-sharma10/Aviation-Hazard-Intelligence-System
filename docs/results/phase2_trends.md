# Phase 2 trends (real ASRS data, 2018-01 to 2026-05)

5,201 reports with a resolved airport in a named FAA region. A report counts toward every hazard category it maps to. These are counts of filed reports, not of incidents.

## Reports per category per year (all regions)

| category | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|
| airspace_atc_conflict | 452 | 512 | 164 | 163 | 102 | 154 | 211 | 316 | 136 |
| altitude_track_deviation | 377 | 354 | 98 | 94 | 66 | 77 | 87 | 139 | 58 |
| equipment_problem | 141 | 201 | 41 | 32 | 99 | 38 | 33 | 57 | 20 |
| procedural_deviation | 775 | 826 | 256 | 274 | 204 | 232 | 297 | 421 | 172 |
| runway_ground_safety | 162 | 168 | 82 | 89 | 76 | 98 | 139 | 173 | 86 |

## Reports per region and category (whole period)

| region | procedural_deviation | altitude_track_deviation | runway_ground_safety | airspace_atc_conflict | equipment_problem |
|---|---|---|---|---|---|
| Alaskan | 16 | 9 | 4 | 12 | 1 |
| Central | 41 | 10 | 15 | 23 | 5 |
| Eastern | 746 | 291 | 199 | 475 | 136 |
| Great Lakes | 384 | 122 | 177 | 212 | 89 |
| New England | 63 | 12 | 30 | 39 | 11 |
| Northwest Mountain | 464 | 216 | 101 | 294 | 101 |
| Southern | 487 | 181 | 174 | 309 | 83 |
| Southwest | 388 | 146 | 123 | 220 | 83 |
| Western-Pacific | 868 | 363 | 250 | 626 | 153 |

## Contributing-factor shares

Mean share of reports per month (weighted by reports per region-month). `cf_share_` is the mean classifier probability, `gold_cf_share_` the share of reports the ASRS analysts coded with the label. Train-period values are out-of-fold (docs/results/phase2_labelling_check.md).

| label | gold share | classifier share |
|---|---|---|
| human_factors | 0.636 | 0.640 |
| procedure | 0.457 | 0.448 |
| environment_non_weather_related | 0.232 | 0.210 |
| aircraft | 0.139 | 0.162 |

![category counts](figures/phase2_category_monthly.png)

![cf shares](figures/phase2_cf_share.png)

