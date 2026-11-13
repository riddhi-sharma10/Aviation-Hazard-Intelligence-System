# Phase 2: search comparison

Graph: 49 nodes, 765 directed edges. 50 query pairs (seed 42), multi-hop pairs first. Edge cost = -log P(Y|X). Paths show association, not causation.

Built from the real out-of-fold TF-IDF labels (`labels_long.csv`) plus gold hazard-category rows (D-18). Every edge has at least 20 supporting reports, P(Y|X) >= 0.05 and lift >= 1.50 (D-28). The graph stays dense (33% of possible directed edges) because 49 labels that co-occur on real reports are inherently well connected; paths are 2 hops on average.

## Summary (mean over queries)

| algorithm | mean path cost | mean hops | mean nodes expanded | mean runtime (us) | queries with cost > Dijkstra |
|---|---|---|---|---|---|
| bfs | 3.162 | 2.20 | 27.9 | 15.4 | 39 |
| dijkstra | 2.596 | 2.24 | 25.2 | 70.0 | 0 |
| astar_min_in_edge | 2.596 | 2.24 | 20.1 | 56.7 | 0 |
| astar_landmarks | 2.596 | 2.24 | 6.4 | 54.7 | 0 |

## Per query (cost / hops / nodes expanded)

| source -> target | bfs | dijkstra | astar_min_in_edge | astar_landmarks |
|---|---|---|---|---|
| Other / Unknown -> Workload | 2.089 / 2 / 20 | 1.267 / 2 / 15 | 1.267 / 2 / 15 | 1.267 / 2 / 6 |
| MEL -> Human-Machine Interface | 2.293 / 2 / 17 | 1.834 / 2 / 22 | 1.834 / 2 / 20 | 1.834 / 2 / 3 |
| Physiological - Other -> equipment_problem | 0.419 / 2 / 11 | 0.321 / 2 / 5 | 0.321 / 2 / 5 | 0.321 / 2 / 3 |
| Airspace Structure -> runway_ground_safety | 1.760 / 2 / 28 | 1.760 / 2 / 28 | 1.760 / 2 / 25 | 1.760 / 2 / 3 |
| Aircraft Equipment -> Communication Breakdown | 2.655 / 2 / 27 | 1.944 / 2 / 10 | 1.944 / 2 / 10 | 1.944 / 2 / 6 |
| altitude_track_deviation -> equipment_problem | 3.883 / 3 / 38 | 2.473 / 3 / 24 | 2.473 / 3 / 24 | 2.473 / 3 / 12 |
| Conflict -> equipment_problem | 4.175 / 3 / 39 | 2.042 / 3 / 21 | 2.042 / 3 / 21 | 2.042 / 3 / 10 |
| Situational Awareness -> Ground Excursion | 3.197 / 2 / 31 | 3.197 / 2 / 32 | 3.197 / 2 / 18 | 3.197 / 2 / 5 |
| Inflight Event / Encounter -> Human Factors | 1.364 / 2 / 26 | 0.434 / 2 / 3 | 0.434 / 2 / 3 | 0.434 / 2 / 3 |
| Airspace Structure -> equipment_problem | 2.961 / 3 / 39 | 1.370 / 3 / 21 | 1.370 / 3 / 21 | 1.370 / 3 / 8 |
| airspace_atc_conflict -> Airport | 2.670 / 2 / 13 | 2.480 / 2 / 22 | 2.480 / 2 / 16 | 2.480 / 2 / 4 |
| Training / Qualification -> Flight Deck/Cabin/Aircraft Event | 2.729 / 2 / 34 | 2.437 / 2 / 32 | 2.437 / 2 / 32 | 2.437 / 2 / 3 |
| airspace_atc_conflict -> Aircraft Equipment | 4.223 / 3 / 33 | 2.407 / 3 / 20 | 2.407 / 3 / 20 | 2.407 / 3 / 12 |
| Software and Automation -> Time Pressure | 1.781 / 2 / 11 | 0.932 / 2 / 13 | 0.932 / 2 / 10 | 0.932 / 2 / 3 |
| Incorrect / Not Installed / Unavailable Part -> Weather | 2.289 / 2 / 33 | 1.762 / 2 / 25 | 1.762 / 2 / 19 | 1.762 / 2 / 7 |
| Software and Automation -> ATC Equipment / Nav Facility / Buildings | 3.362 / 2 / 19 | 2.940 / 2 / 34 | 2.940 / 2 / 13 | 2.940 / 2 / 4 |
| Procedure -> runway_ground_safety | 2.396 / 2 / 29 | 2.396 / 2 / 28 | 2.396 / 2 / 27 | 2.396 / 2 / 3 |
| Airspace Violation -> Airport | 2.590 / 2 / 26 | 2.011 / 2 / 29 | 2.011 / 2 / 23 | 2.011 / 2 / 8 |
| MEL -> runway_ground_safety | 3.023 / 2 / 38 | 2.440 / 3 / 31 | 2.440 / 3 / 30 | 2.440 / 3 / 4 |
| Ground Incursion -> Deviation - Speed | 3.751 / 2 / 31 | 3.496 / 2 / 35 | 3.496 / 2 / 21 | 3.496 / 2 / 13 |
| Other / Unknown -> Staffing | 3.329 / 2 / 29 | 3.329 / 2 / 38 | 3.329 / 2 / 15 | 3.329 / 2 / 3 |
| Aircraft -> Ground Event / Encounter | 3.903 / 2 / 17 | 2.669 / 2 / 19 | 2.669 / 2 / 19 | 2.669 / 2 / 3 |
| Airport -> MEL | 5.951 / 3 / 40 | 5.846 / 3 / 40 | 5.846 / 3 / 38 | 5.846 / 3 / 11 |
| Human Factors -> Other / Unknown | 4.774 / 2 / 35 | 4.774 / 2 / 36 | 4.774 / 2 / 21 | 4.774 / 2 / 7 |
| Weather -> Airspace Violation | 4.065 / 2 / 22 | 3.432 / 2 / 34 | 3.432 / 2 / 31 | 3.432 / 2 / 12 |
| Airport -> Manuals | 4.408 / 2 / 33 | 4.303 / 2 / 37 | 4.303 / 2 / 32 | 4.303 / 2 / 9 |
| Aircraft -> Other / Unknown | 6.072 / 3 / 36 | 5.461 / 3 / 37 | 5.461 / 3 / 22 | 5.461 / 3 / 11 |
| Ground Event / Encounter -> Airspace Structure | 3.419 / 2 / 25 | 2.334 / 2 / 25 | 2.334 / 2 / 24 | 2.334 / 2 / 9 |
| Company Policy -> MEL | 4.118 / 2 / 39 | 4.118 / 2 / 40 | 4.118 / 2 / 33 | 4.118 / 2 / 4 |
| runway_ground_safety -> Chart or Publication | 3.431 / 2 / 26 | 3.214 / 2 / 30 | 3.214 / 2 / 10 | 3.214 / 2 / 8 |
| Flight Deck/Cabin/Aircraft Event -> airspace_atc_conflict | 3.045 / 3 / 38 | 2.478 / 3 / 19 | 2.478 / 3 / 19 | 2.478 / 3 / 16 |
| Company Policy -> Aircraft | 1.703 / 2 / 35 | 1.134 / 2 / 13 | 1.134 / 2 / 13 | 1.134 / 2 / 4 |
| Confusion -> MEL | 5.667 / 3 / 41 | 5.606 / 3 / 40 | 5.606 / 3 / 38 | 5.606 / 3 / 5 |
| Manuals -> ATC Equipment / Nav Facility / Buildings | 2.926 / 2 / 22 | 2.864 / 2 / 37 | 2.864 / 2 / 17 | 2.864 / 2 / 5 |
| Ground Event / Encounter -> Other / Unknown | 4.606 / 2 / 31 | 4.534 / 2 / 37 | 4.534 / 2 / 24 | 4.534 / 2 / 5 |
| Software and Automation -> Distraction | 1.577 / 2 / 29 | 0.635 / 2 / 10 | 0.635 / 2 / 10 | 0.635 / 2 / 3 |
| altitude_track_deviation -> Conflict | 1.989 / 2 / 11 | 1.989 / 2 / 16 | 1.989 / 2 / 10 | 1.989 / 2 / 3 |
| equipment_problem -> Ground Event / Encounter | 2.850 / 2 / 10 | 2.850 / 2 / 19 | 2.850 / 2 / 19 | 2.850 / 2 / 3 |
| Airspace Violation -> Troubleshooting | 3.271 / 2 / 30 | 1.564 / 2 / 20 | 1.564 / 2 / 17 | 1.564 / 2 / 7 |
| Equipment / Tooling -> Weather | 1.926 / 2 / 21 | 1.926 / 2 / 29 | 1.926 / 2 / 19 | 1.926 / 2 / 11 |
| Airspace Violation -> Flight Deck/Cabin/Aircraft Event | 3.019 / 2 / 33 | 2.860 / 2 / 34 | 2.860 / 2 / 34 | 2.860 / 2 / 3 |
| Procedure -> Ground Excursion | 5.387 / 2 / 32 | 3.433 / 3 / 33 | 3.433 / 3 / 22 | 3.433 / 3 / 10 |
| Fatigue -> Airport | 3.045 / 2 / 30 | 2.030 / 2 / 30 | 2.030 / 2 / 26 | 2.030 / 2 / 8 |
| airspace_atc_conflict -> MEL | 6.995 / 4 / 41 | 6.611 / 4 / 40 | 6.611 / 4 / 38 | 6.611 / 4 / 14 |
| runway_ground_safety -> Deviation - Track / Heading | 3.281 / 2 / 10 | 3.281 / 2 / 31 | 3.281 / 2 / 17 | 3.281 / 2 / 7 |
| Ground Event / Encounter -> equipment_problem | 1.627 / 2 / 38 | 1.627 / 2 / 21 | 1.627 / 2 / 19 | 1.627 / 2 / 3 |
| Ground Event / Encounter -> Aircraft Equipment | 2.774 / 2 / 36 | 1.460 / 2 / 14 | 1.460 / 2 / 14 | 1.460 / 2 / 3 |
| Flight Deck/Cabin/Aircraft Event -> equipment_problem | 0.562 / 2 / 10 | 0.507 / 2 / 4 | 0.507 / 2 / 4 | 0.507 / 2 / 3 |
| Human Factors -> Ground Event / Encounter | 3.299 / 2 / 30 | 2.014 / 2 / 17 | 2.014 / 2 / 17 | 2.014 / 2 / 4 |
| Deviation - Speed -> Communication Breakdown | 1.475 / 2 / 20 | 0.951 / 2 / 11 | 0.951 / 2 / 11 | 0.951 / 2 / 8 |
