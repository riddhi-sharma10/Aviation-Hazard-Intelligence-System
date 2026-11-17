# Phase 1 F1 table - eval set (500 reports)

Gold = ASRS analyst codes, canonicalised to taxonomy v1. 95% CIs from 1000 bootstrap resamples of reports. Macro F1 averages over labels with gold support. primary_problem is single-label, so its micro F1 equals accuracy. human_factor_coded = only reports where ASRS coded a human factor.

### anomaly (n=500)

| system | micro P | micro R | micro F1 [95% CI] | macro F1 [95% CI] |
|---|---|---|---|---|
| distilbert | 0.649 | 0.812 | 0.722 [0.704, 0.738] | 0.543 [0.507, 0.572] |
| distilbert_512 | 0.673 | 0.784 | 0.725 [0.706, 0.742] | 0.535 [0.499, 0.565] |
| keyword_rules | 0.535 | 0.461 | 0.495 [0.472, 0.518] | 0.333 [0.295, 0.364] |
| mini_transformer_base | 0.666 | 0.790 | 0.723 [0.705, 0.742] | 0.588 [0.550, 0.618] |
| mini_transformer_small | 0.674 | 0.790 | 0.727 [0.709, 0.746] | 0.599 [0.562, 0.632] |
| prevalence | 0.482 | 0.433 | 0.456 [0.434, 0.481] | 0.093 [0.089, 0.096] |
| tfidf_logreg | 0.724 | 0.799 | 0.760 [0.743, 0.777] | 0.635 [0.596, 0.667] |

### contributing_factor (n=500)

| system | micro P | micro R | micro F1 [95% CI] | macro F1 [95% CI] |
|---|---|---|---|---|
| distilbert | 0.677 | 0.707 | 0.692 [0.673, 0.711] | 0.406 [0.354, 0.491] |
| distilbert_512 | 0.679 | 0.722 | 0.700 [0.681, 0.720] | 0.421 [0.364, 0.513] |
| keyword_rules | 0.311 | 0.424 | 0.359 [0.334, 0.384] | 0.285 [0.230, 0.341] |
| mini_transformer_base | 0.657 | 0.702 | 0.679 [0.657, 0.702] | 0.378 [0.336, 0.461] |
| mini_transformer_small | 0.651 | 0.682 | 0.666 [0.644, 0.689] | 0.430 [0.345, 0.500] |
| prevalence | 0.520 | 0.546 | 0.533 [0.511, 0.555] | 0.085 [0.083, 0.099] |
| tfidf_logreg | 0.674 | 0.696 | 0.685 [0.663, 0.708] | 0.390 [0.336, 0.477] |

### primary_problem (n=500)

| system | micro P | micro R | micro F1 [95% CI] | macro F1 [95% CI] |
|---|---|---|---|---|
| distilbert | 0.720 | 0.720 | 0.720 [0.680, 0.760] | 0.458 [0.361, 0.531] |
| distilbert_512 | 0.716 | 0.716 | 0.716 [0.676, 0.752] | 0.448 [0.350, 0.517] |
| keyword_rules | 0.284 | 0.284 | 0.284 [0.246, 0.322] | 0.215 [0.145, 0.280] |
| mini_transformer_base | 0.662 | 0.662 | 0.662 [0.622, 0.700] | 0.406 [0.310, 0.475] |
| mini_transformer_small | 0.682 | 0.682 | 0.682 [0.642, 0.722] | 0.424 [0.329, 0.491] |
| prevalence | 0.336 | 0.336 | 0.336 [0.294, 0.378] | 0.039 [0.036, 0.048] |
| tfidf_logreg | 0.692 | 0.692 | 0.692 [0.652, 0.730] | 0.411 [0.306, 0.479] |

### human_factor (n=500)

| system | micro P | micro R | micro F1 [95% CI] | macro F1 [95% CI] |
|---|---|---|---|---|
| distilbert | 0.404 | 0.649 | 0.498 [0.469, 0.524] | 0.337 [0.301, 0.371] |
| distilbert_512 | 0.405 | 0.679 | 0.508 [0.481, 0.533] | 0.374 [0.325, 0.413] |
| keyword_rules | 0.408 | 0.217 | 0.284 [0.249, 0.317] | 0.305 [0.251, 0.346] |
| mini_transformer_base | 0.387 | 0.695 | 0.497 [0.470, 0.523] | 0.387 [0.333, 0.431] |
| mini_transformer_small | 0.402 | 0.675 | 0.504 [0.478, 0.530] | 0.349 [0.314, 0.382] |
| prevalence | 0.371 | 0.431 | 0.399 [0.367, 0.427] | 0.090 [0.084, 0.096] |
| tfidf_logreg | 0.441 | 0.664 | 0.530 [0.503, 0.557] | 0.436 [0.381, 0.478] |

### human_factor_coded (n=401)

| system | micro P | micro R | micro F1 [95% CI] | macro F1 [95% CI] |
|---|---|---|---|---|
| distilbert | 0.477 | 0.649 | 0.550 [0.526, 0.576] | 0.370 [0.337, 0.404] |
| distilbert_512 | 0.471 | 0.679 | 0.556 [0.532, 0.582] | 0.407 [0.362, 0.451] |
| keyword_rules | 0.478 | 0.217 | 0.299 [0.264, 0.332] | 0.323 [0.273, 0.364] |
| mini_transformer_base | 0.451 | 0.695 | 0.547 [0.522, 0.570] | 0.424 [0.371, 0.464] |
| mini_transformer_small | 0.470 | 0.675 | 0.554 [0.530, 0.581] | 0.384 [0.352, 0.418] |
| prevalence | 0.463 | 0.431 | 0.446 [0.414, 0.480] | 0.105 [0.100, 0.111] |
| tfidf_logreg | 0.517 | 0.664 | 0.581 [0.558, 0.607] | 0.474 [0.418, 0.517] |

## Paired bootstrap: distilbert_512 - tfidf_logreg

| axis | micro diff [95% CI] | p | macro diff [95% CI] | p |
|---|---|---|---|---|
| anomaly | -0.035 [-0.052, -0.019] | 0.000 | -0.100 [-0.143, -0.055] | 0.000 |
| contributing_factor | +0.015 [-0.001, +0.032] | 0.066 | +0.032 [+0.008, +0.057] | 0.014 |
| primary_problem | +0.024 [-0.006, +0.054] | 0.138 | +0.041 [-0.034, +0.118] | 0.258 |
| human_factor | -0.022 [-0.044, -0.001] | 0.040 | -0.061 [-0.108, -0.016] | 0.014 |

## Paired bootstrap: mini_transformer_small - tfidf_logreg

| axis | micro diff [95% CI] | p | macro diff [95% CI] | p |
|---|---|---|---|---|
| anomaly | -0.032 [-0.048, -0.018] | 0.000 | -0.036 [-0.072, +0.005] | 0.076 |
| contributing_factor | -0.019 [-0.036, -0.000] | 0.050 | +0.024 [-0.070, +0.093] | 0.636 |
| primary_problem | -0.010 [-0.038, +0.020] | 0.560 | +0.016 [-0.042, +0.070] | 0.564 |
| human_factor | -0.026 [-0.047, -0.005] | 0.022 | -0.083 [-0.130, -0.042] | 0.000 |

## Paired bootstrap: mini_transformer_base - tfidf_logreg

| axis | micro diff [95% CI] | p | macro diff [95% CI] | p |
|---|---|---|---|---|
| anomaly | -0.036 [-0.050, -0.022] | 0.000 | -0.048 [-0.081, -0.013] | 0.016 |
| contributing_factor | -0.006 [-0.024, +0.012] | 0.514 | -0.009 [-0.050, +0.027] | 0.664 |
| primary_problem | -0.030 [-0.062, +0.000] | 0.056 | -0.003 [-0.079, +0.073] | 0.940 |
| human_factor | -0.033 [-0.053, -0.011] | 0.002 | -0.048 [-0.094, -0.008] | 0.022 |

## Paired bootstrap: mini_transformer_base - distilbert_512

| axis | micro diff [95% CI] | p | macro diff [95% CI] | p |
|---|---|---|---|---|
| anomaly | -0.001 [-0.017, +0.015] | 0.852 | +0.052 [+0.012, +0.091] | 0.016 |
| contributing_factor | -0.021 [-0.039, -0.005] | 0.010 | -0.041 [-0.086, -0.004] | 0.024 |
| primary_problem | -0.054 [-0.084, -0.020] | 0.000 | -0.045 [-0.093, +0.002] | 0.052 |
| human_factor | -0.011 [-0.030, +0.008] | 0.266 | +0.013 [-0.030, +0.052] | 0.536 |

## Paired bootstrap: mini_transformer_small - distilbert_512

| axis | micro diff [95% CI] | p | macro diff [95% CI] | p |
|---|---|---|---|---|
| anomaly | +0.003 [-0.012, +0.017] | 0.716 | +0.064 [+0.025, +0.102] | 0.000 |
| contributing_factor | -0.034 [-0.052, -0.017] | 0.000 | -0.009 [-0.100, +0.062] | 0.902 |
| primary_problem | -0.033 [-0.062, -0.002] | 0.036 | -0.026 [-0.083, +0.032] | 0.330 |
| human_factor | -0.003 [-0.020, +0.013] | 0.706 | -0.022 [-0.062, +0.015] | 0.284 |

## Per-class: tfidf_logreg

### anomaly

| label | precision | recall | f1 | support |
|---|---|---|---|---|
| Deviation / Discrepancy - Procedural | 0.546 | 0.968 | 0.698 | 252 |
| Aircraft Equipment | 0.885 | 0.900 | 0.892 | 230 |
| Inflight Event / Encounter | 0.831 | 0.843 | 0.837 | 140 |
| Conflict | 0.932 | 0.880 | 0.905 | 125 |
| Ground Event / Encounter | 0.759 | 0.673 | 0.714 | 98 |
| ATC Issue | 0.867 | 0.605 | 0.712 | 86 |
| Deviation - Altitude | 0.629 | 0.579 | 0.603 | 38 |
| Ground Incursion | 0.500 | 0.310 | 0.383 | 29 |
| Flight Deck/Cabin/Aircraft Event | 0.762 | 0.615 | 0.681 | 26 |
| Ground Excursion | 0.600 | 0.545 | 0.571 | 22 |
| Deviation - Track / Heading | 0.650 | 0.619 | 0.634 | 21 |
| Deviation - Speed | 0.812 | 0.650 | 0.722 | 20 |
| Airspace Violation | 0.700 | 0.438 | 0.538 | 16 |
| No Specific Anomaly Occurred | 0.000 | 0.000 | 0.000 | 9 |
| Other | 0.000 | 0.000 | 0.000 | 0 |

### contributing_factor

| label | precision | recall | f1 | support |
|---|---|---|---|---|
| Human Factors | 0.746 | 0.895 | 0.814 | 295 |
| Aircraft | 0.855 | 0.893 | 0.874 | 225 |
| Procedure | 0.399 | 0.743 | 0.519 | 109 |
| Weather | 0.745 | 0.603 | 0.667 | 58 |
| Environment - Non Weather Related | 0.579 | 0.407 | 0.478 | 54 |
| Airport | 0.718 | 0.549 | 0.622 | 51 |
| Airspace Structure | 0.435 | 0.238 | 0.308 | 42 |
| Software and Automation | 0.500 | 0.028 | 0.053 | 36 |
| Chart or Publication | 0.615 | 0.250 | 0.356 | 32 |
| ATC Equipment / Nav Facility / Buildings | 0.800 | 0.400 | 0.533 | 20 |
| Company Policy | 0.182 | 0.167 | 0.174 | 12 |
| Manuals | 1.000 | 0.125 | 0.222 | 8 |
| MEL | 0.250 | 0.200 | 0.222 | 5 |
| Staffing | 1.000 | 0.250 | 0.400 | 4 |
| Equipment / Tooling | 0.000 | 0.000 | 0.000 | 1 |
| Incorrect / Not Installed / Unavailable Part | 0.000 | 0.000 | 0.000 | 1 |
| Logbook Entry | 0.000 | 0.000 | 0.000 | 0 |

### primary_problem

| label | precision | recall | f1 | support |
|---|---|---|---|---|
| Aircraft | 0.893 | 0.898 | 0.896 | 177 |
| Human Factors | 0.601 | 0.887 | 0.716 | 168 |
| Ambiguous | 0.818 | 0.184 | 0.300 | 49 |
| Procedure | 0.190 | 0.138 | 0.160 | 29 |
| Airport | 0.556 | 0.250 | 0.345 | 20 |
| Weather | 0.706 | 0.667 | 0.686 | 18 |
| ATC Equipment / Nav Facility / Buildings | 0.667 | 0.222 | 0.333 | 9 |
| Chart or Publication | 1.000 | 0.222 | 0.364 | 9 |
| Airspace Structure | 0.667 | 0.250 | 0.364 | 8 |
| Software and Automation | 0.000 | 0.000 | 0.000 | 6 |
| Environment - Non Weather Related | 0.167 | 0.200 | 0.182 | 5 |
| Company Policy | 0.000 | 0.000 | 0.000 | 1 |
| Staffing | 1.000 | 1.000 | 1.000 | 1 |
| Equipment / Tooling | 0.000 | 0.000 | 0.000 | 0 |
| Incorrect / Not Installed / Unavailable Part | 0.000 | 0.000 | 0.000 | 0 |
| Logbook Entry | 0.000 | 0.000 | 0.000 | 0 |
| MEL | 0.000 | 0.000 | 0.000 | 0 |
| Manuals | 0.000 | 0.000 | 0.000 | 0 |

### human_factor

| label | precision | recall | f1 | support |
|---|---|---|---|---|
| Situational Awareness | 0.493 | 0.922 | 0.643 | 205 |
| Communication Breakdown | 0.592 | 0.777 | 0.672 | 166 |
| Workload | 0.352 | 0.430 | 0.387 | 100 |
| Troubleshooting | 0.510 | 0.768 | 0.613 | 95 |
| Time Pressure | 0.305 | 0.392 | 0.343 | 74 |
| Confusion | 0.287 | 0.578 | 0.383 | 64 |
| Distraction | 0.259 | 0.558 | 0.354 | 52 |
| Training / Qualification | 0.436 | 0.490 | 0.462 | 49 |
| Human-Machine Interface | 0.387 | 0.480 | 0.429 | 25 |
| Fatigue | 1.000 | 0.417 | 0.588 | 12 |
| Other / Unknown | 0.000 | 0.000 | 0.000 | 11 |
| Physiological - Other | 0.667 | 0.250 | 0.364 | 8 |

