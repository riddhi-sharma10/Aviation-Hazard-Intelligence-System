# Phase 1 F1 table - dev set (200 reports)

Gold = ASRS analyst codes, canonicalised to taxonomy v1. 95% CIs from 1000 bootstrap resamples of reports. Macro F1 averages over labels with gold support. primary_problem is single-label, so its micro F1 equals accuracy. human_factor_coded = only reports where ASRS coded a human factor.

### anomaly (n=200)

| system | micro P | micro R | micro F1 [95% CI] | macro F1 [95% CI] |
|---|---|---|---|---|
| distilbert | 0.761 | 0.816 | 0.787 [0.759, 0.813] | 0.583 [0.508, 0.633] |
| distilbert_512 | 0.789 | 0.789 | 0.789 [0.762, 0.815] | 0.565 [0.490, 0.619] |
| keyword_rules | 0.640 | 0.493 | 0.557 [0.516, 0.596] | 0.378 [0.309, 0.436] |
| llm_few_shot_v1+verify@0.5__claude-code-sonnet | 0.784 | 0.555 | 0.650 [0.618, 0.682] | 0.617 [0.531, 0.665] |
| llm_few_shot_v1__claude-code-sonnet | 0.777 | 0.584 | 0.667 [0.635, 0.697] | 0.627 [0.546, 0.673] |
| llm_structured_v1+verify@0.5__claude-code-sonnet | 0.695 | 0.468 | 0.559 [0.524, 0.595] | 0.581 [0.516, 0.631] |
| llm_structured_v1__claude-code-sonnet | 0.691 | 0.476 | 0.564 [0.529, 0.600] | 0.587 [0.521, 0.635] |
| llm_zero_shot_v1+verify@0.5__claude-code-sonnet | 0.764 | 0.516 | 0.616 [0.586, 0.647] | 0.599 [0.512, 0.647] |
| llm_zero_shot_v1__claude-code-sonnet | 0.743 | 0.522 | 0.613 [0.583, 0.644] | 0.595 [0.506, 0.643] |
| mini_transformer_base | 0.762 | 0.807 | 0.784 [0.756, 0.810] | 0.619 [0.550, 0.672] |
| mini_transformer_small | 0.752 | 0.797 | 0.774 [0.746, 0.802] | 0.624 [0.558, 0.673] |
| prevalence | 0.623 | 0.516 | 0.564 [0.527, 0.602] | 0.109 [0.103, 0.119] |
| tfidf_logreg | 0.801 | 0.824 | 0.812 [0.785, 0.838] | 0.668 [0.596, 0.717] |

### contributing_factor (n=200)

| system | micro P | micro R | micro F1 [95% CI] | macro F1 [95% CI] |
|---|---|---|---|---|
| distilbert | 0.760 | 0.737 | 0.748 [0.717, 0.780] | 0.455 [0.386, 0.563] |
| distilbert_512 | 0.752 | 0.732 | 0.742 [0.713, 0.772] | 0.391 [0.338, 0.492] |
| keyword_rules | 0.343 | 0.397 | 0.368 [0.330, 0.404] | 0.228 [0.194, 0.295] |
| llm_few_shot_v1+verify@0.5__claude-code-sonnet | 0.716 | 0.500 | 0.589 [0.550, 0.626] | 0.343 [0.282, 0.429] |
| llm_few_shot_v1__claude-code-sonnet | 0.669 | 0.536 | 0.595 [0.557, 0.632] | 0.326 [0.286, 0.409] |
| llm_structured_v1+verify@0.5__claude-code-sonnet | 0.721 | 0.500 | 0.590 [0.548, 0.630] | 0.381 [0.319, 0.465] |
| llm_structured_v1__claude-code-sonnet | 0.687 | 0.514 | 0.588 [0.548, 0.628] | 0.345 [0.300, 0.423] |
| llm_zero_shot_v1+verify@0.5__claude-code-sonnet | 0.741 | 0.541 | 0.625 [0.586, 0.663] | 0.390 [0.345, 0.472] |
| llm_zero_shot_v1__claude-code-sonnet | 0.697 | 0.550 | 0.615 [0.576, 0.654] | 0.367 [0.328, 0.447] |
| mini_transformer_base | 0.738 | 0.701 | 0.719 [0.685, 0.751] | 0.418 [0.360, 0.523] |
| mini_transformer_small | 0.714 | 0.699 | 0.706 [0.672, 0.742] | 0.394 [0.337, 0.501] |
| prevalence | 0.585 | 0.560 | 0.572 [0.540, 0.607] | 0.105 [0.102, 0.128] |
| tfidf_logreg | 0.748 | 0.703 | 0.725 [0.692, 0.757] | 0.388 [0.329, 0.493] |

### primary_problem (n=200)

| system | micro P | micro R | micro F1 [95% CI] | macro F1 [95% CI] |
|---|---|---|---|---|
| distilbert | 0.665 | 0.665 | 0.665 [0.600, 0.730] | 0.383 [0.288, 0.521] |
| distilbert_512 | 0.660 | 0.660 | 0.660 [0.595, 0.725] | 0.321 [0.247, 0.450] |
| keyword_rules | 0.285 | 0.285 | 0.285 [0.230, 0.355] | 0.145 [0.116, 0.235] |
| llm_few_shot_v1+verify@0.5__claude-code-sonnet | 0.602 | 0.575 | 0.588 [0.523, 0.653] | 0.283 [0.240, 0.422] |
| llm_few_shot_v1__claude-code-sonnet | 0.595 | 0.595 | 0.595 [0.530, 0.660] | 0.272 [0.239, 0.408] |
| llm_structured_v1+verify@0.5__claude-code-sonnet | 0.615 | 0.590 | 0.602 [0.534, 0.667] | 0.338 [0.271, 0.463] |
| llm_structured_v1__claude-code-sonnet | 0.595 | 0.595 | 0.595 [0.525, 0.660] | 0.292 [0.264, 0.426] |
| llm_zero_shot_v1+verify@0.5__claude-code-sonnet | 0.604 | 0.595 | 0.599 [0.533, 0.662] | 0.358 [0.297, 0.508] |
| llm_zero_shot_v1__claude-code-sonnet | 0.600 | 0.600 | 0.600 [0.535, 0.665] | 0.346 [0.292, 0.496] |
| mini_transformer_base | 0.685 | 0.685 | 0.685 [0.615, 0.745] | 0.439 [0.313, 0.581] |
| mini_transformer_small | 0.665 | 0.665 | 0.665 [0.595, 0.730] | 0.397 [0.306, 0.541] |
| prevalence | 0.275 | 0.275 | 0.275 [0.210, 0.340] | 0.033 [0.029, 0.053] |
| tfidf_logreg | 0.640 | 0.640 | 0.640 [0.570, 0.705] | 0.315 [0.240, 0.441] |

### human_factor (n=200)

| system | micro P | micro R | micro F1 [95% CI] | macro F1 [95% CI] |
|---|---|---|---|---|
| distilbert | 0.447 | 0.548 | 0.492 [0.447, 0.535] | 0.301 [0.259, 0.358] |
| distilbert_512 | 0.457 | 0.566 | 0.506 [0.460, 0.544] | 0.311 [0.268, 0.366] |
| keyword_rules | 0.450 | 0.179 | 0.257 [0.206, 0.305] | 0.248 [0.173, 0.307] |
| llm_few_shot_v1+verify@0.5__claude-code-sonnet | 0.637 | 0.331 | 0.436 [0.387, 0.480] | 0.340 [0.257, 0.394] |
| llm_few_shot_v1__claude-code-sonnet | 0.626 | 0.347 | 0.447 [0.399, 0.490] | 0.343 [0.264, 0.397] |
| llm_structured_v1+verify@0.5__claude-code-sonnet | 0.654 | 0.277 | 0.390 [0.340, 0.439] | 0.296 [0.223, 0.348] |
| llm_structured_v1__claude-code-sonnet | 0.647 | 0.287 | 0.397 [0.349, 0.445] | 0.301 [0.231, 0.352] |
| llm_zero_shot_v1+verify@0.5__claude-code-sonnet | 0.670 | 0.303 | 0.417 [0.367, 0.465] | 0.313 [0.243, 0.367] |
| llm_zero_shot_v1__claude-code-sonnet | 0.657 | 0.308 | 0.419 [0.370, 0.465] | 0.313 [0.243, 0.366] |
| mini_transformer_base | 0.449 | 0.636 | 0.527 [0.484, 0.564] | 0.403 [0.325, 0.467] |
| mini_transformer_small | 0.419 | 0.559 | 0.479 [0.436, 0.517] | 0.293 [0.255, 0.344] |
| prevalence | 0.415 | 0.387 | 0.400 [0.360, 0.438] | 0.097 [0.088, 0.111] |
| tfidf_logreg | 0.442 | 0.573 | 0.499 [0.458, 0.539] | 0.391 [0.312, 0.451] |

### human_factor_coded (n=158)

| system | micro P | micro R | micro F1 [95% CI] | macro F1 [95% CI] |
|---|---|---|---|---|
| distilbert | 0.520 | 0.548 | 0.533 [0.490, 0.575] | 0.326 [0.286, 0.380] |
| distilbert_512 | 0.525 | 0.566 | 0.545 [0.502, 0.584] | 0.336 [0.294, 0.393] |
| keyword_rules | 0.503 | 0.179 | 0.265 [0.214, 0.313] | 0.257 [0.183, 0.312] |
| llm_few_shot_v1+verify@0.5__claude-code-sonnet | 0.679 | 0.331 | 0.445 [0.397, 0.488] | 0.346 [0.269, 0.397] |
| llm_few_shot_v1__claude-code-sonnet | 0.674 | 0.347 | 0.458 [0.411, 0.502] | 0.351 [0.273, 0.404] |
| llm_structured_v1+verify@0.5__claude-code-sonnet | 0.700 | 0.277 | 0.397 [0.348, 0.447] | 0.299 [0.227, 0.351] |
| llm_structured_v1__claude-code-sonnet | 0.695 | 0.287 | 0.406 [0.357, 0.454] | 0.305 [0.235, 0.358] |
| llm_zero_shot_v1+verify@0.5__claude-code-sonnet | 0.707 | 0.303 | 0.424 [0.374, 0.473] | 0.317 [0.246, 0.371] |
| llm_zero_shot_v1__claude-code-sonnet | 0.698 | 0.308 | 0.427 [0.377, 0.474] | 0.317 [0.248, 0.371] |
| mini_transformer_base | 0.515 | 0.636 | 0.569 [0.532, 0.605] | 0.431 [0.359, 0.487] |
| mini_transformer_small | 0.477 | 0.559 | 0.515 [0.473, 0.551] | 0.316 [0.280, 0.364] |
| prevalence | 0.525 | 0.387 | 0.446 [0.407, 0.484] | 0.114 [0.106, 0.130] |
| tfidf_logreg | 0.514 | 0.573 | 0.542 [0.503, 0.579] | 0.422 [0.348, 0.476] |

## Per-class: tfidf_logreg

### anomaly

| label | precision | recall | f1 | support |
|---|---|---|---|---|
| Deviation / Discrepancy - Procedural | 0.751 | 0.966 | 0.845 | 147 |
| Aircraft Equipment | 0.932 | 0.941 | 0.937 | 102 |
| Inflight Event / Encounter | 0.875 | 0.714 | 0.787 | 49 |
| Conflict | 0.833 | 0.875 | 0.854 | 40 |
| Ground Event / Encounter | 0.794 | 0.771 | 0.783 | 35 |
| ATC Issue | 0.760 | 0.613 | 0.679 | 31 |
| Deviation - Altitude | 0.650 | 0.650 | 0.650 | 20 |
| Deviation - Track / Heading | 0.875 | 0.467 | 0.609 | 15 |
| Flight Deck/Cabin/Aircraft Event | 0.667 | 0.615 | 0.640 | 13 |
| Ground Excursion | 0.778 | 0.778 | 0.778 | 9 |
| Airspace Violation | 1.000 | 0.250 | 0.400 | 8 |
| Ground Incursion | 0.444 | 0.667 | 0.533 | 6 |
| No Specific Anomaly Occurred | 0.000 | 0.000 | 0.000 | 5 |
| Deviation - Speed | 0.750 | 1.000 | 0.857 | 3 |
| Other | 0.000 | 0.000 | 0.000 | 0 |

### contributing_factor

| label | precision | recall | f1 | support |
|---|---|---|---|---|
| Human Factors | 0.773 | 0.838 | 0.804 | 130 |
| Aircraft | 0.900 | 0.952 | 0.925 | 104 |
| Procedure | 0.671 | 0.589 | 0.627 | 90 |
| Airspace Structure | 0.273 | 0.167 | 0.207 | 18 |
| Environment - Non Weather Related | 0.750 | 0.500 | 0.600 | 18 |
| Airport | 0.615 | 0.533 | 0.571 | 15 |
| Weather | 0.615 | 0.615 | 0.615 | 13 |
| Chart or Publication | 0.500 | 0.083 | 0.143 | 12 |
| MEL | 1.000 | 0.400 | 0.571 | 5 |
| Software and Automation | 0.000 | 0.000 | 0.000 | 5 |
| Company Policy | 0.286 | 0.500 | 0.364 | 4 |
| ATC Equipment / Nav Facility / Buildings | 0.000 | 0.000 | 0.000 | 2 |
| Incorrect / Not Installed / Unavailable Part | 0.000 | 0.000 | 0.000 | 1 |
| Logbook Entry | 0.000 | 0.000 | 0.000 | 1 |
| Equipment / Tooling | 0.000 | 0.000 | 0.000 | 0 |
| Manuals | 0.000 | 0.000 | 0.000 | 0 |
| Staffing | 0.000 | 0.000 | 0.000 | 0 |

### primary_problem

| label | precision | recall | f1 | support |
|---|---|---|---|---|
| Aircraft | 0.829 | 0.883 | 0.855 | 77 |
| Human Factors | 0.522 | 0.855 | 0.648 | 55 |
| Procedure | 0.125 | 0.036 | 0.056 | 28 |
| Ambiguous | 0.429 | 0.200 | 0.273 | 15 |
| Airport | 1.000 | 0.625 | 0.769 | 8 |
| Weather | 0.600 | 0.429 | 0.500 | 7 |
| Airspace Structure | 0.000 | 0.000 | 0.000 | 3 |
| Chart or Publication | 0.000 | 0.000 | 0.000 | 2 |
| ATC Equipment / Nav Facility / Buildings | 1.000 | 1.000 | 1.000 | 1 |
| Company Policy | 0.000 | 0.000 | 0.000 | 1 |
| Environment - Non Weather Related | 0.000 | 0.000 | 0.000 | 1 |
| Incorrect / Not Installed / Unavailable Part | 0.000 | 0.000 | 0.000 | 1 |
| MEL | 0.000 | 0.000 | 0.000 | 1 |
| Equipment / Tooling | 0.000 | 0.000 | 0.000 | 0 |
| Logbook Entry | 0.000 | 0.000 | 0.000 | 0 |
| Manuals | 0.000 | 0.000 | 0.000 | 0 |
| Software and Automation | 0.000 | 0.000 | 0.000 | 0 |
| Staffing | 0.000 | 0.000 | 0.000 | 0 |

### human_factor

| label | precision | recall | f1 | support |
|---|---|---|---|---|
| Situational Awareness | 0.566 | 0.854 | 0.680 | 96 |
| Communication Breakdown | 0.553 | 0.671 | 0.606 | 70 |
| Time Pressure | 0.429 | 0.447 | 0.438 | 47 |
| Workload | 0.358 | 0.404 | 0.380 | 47 |
| Troubleshooting | 0.458 | 0.717 | 0.559 | 46 |
| Confusion | 0.317 | 0.452 | 0.373 | 42 |
| Distraction | 0.229 | 0.478 | 0.310 | 23 |
| Human-Machine Interface | 0.222 | 0.182 | 0.200 | 22 |
| Training / Qualification | 0.333 | 0.364 | 0.348 | 22 |
| Other / Unknown | 0.000 | 0.000 | 0.000 | 9 |
| Fatigue | 1.000 | 0.667 | 0.800 | 3 |
| Physiological - Other | 0.000 | 0.000 | 0.000 | 2 |

