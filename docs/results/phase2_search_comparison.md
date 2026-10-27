# Phase 2: search comparison

Graph: 49 nodes, 1241 directed edges. 50 query pairs (seed 42), multi-hop pairs first. Edge cost = -log P(Y|X). Paths show association, not causation.

Built from the real out-of-fold TF-IDF labels (`labels_long.csv`, 51,319 reports) plus gold hazard-category rows (D-18).
`min_support` 20, `min_cond_prob` 0.05.

**Reading.** All three cost-aware searches return identical costs on all 50 queries (A* is optimal, as the tests also
show). BFS finds a path with fewer hops but a costlier one on 36 of 50 queries (mean cost 3.99 vs 3.43), because it ignores
edge strength. The landmark A* expands about 5x fewer nodes than Dijkstra (7.4 vs 34.4); the cheapest-edge heuristic helps
only modestly (26.6). BFS is the fastest in wall time because the graph is tiny (49 nodes) and it does no cost bookkeeping.
Runtime differences here are microseconds and mostly reflect Python overhead, so the nodes-expanded column is the fair
comparison. The graph is dense (1,241 of 2,352 possible directed edges), so most paths are 1 to 3 hops. A path is an
association between co-occurring labels, not evidence of causation.

## Summary (mean over queries)

| algorithm | mean path cost | mean hops | mean nodes expanded | mean runtime (us) | queries with cost > Dijkstra |
|---|---|---|---|---|---|
| bfs | 3.994 | 2.20 | 34.5 | 99.3 | 36 |
| dijkstra | 3.428 | 2.34 | 34.4 | 528.7 | 0 |
| astar_min_in_edge | 3.428 | 2.34 | 26.6 | 419.8 | 0 |
| astar_landmarks | 3.428 | 2.34 | 7.4 | 331.4 | 0 |

## Per query (cost / hops / nodes expanded)

| source -> target | bfs | dijkstra | astar_min_in_edge | astar_landmarks |
|---|---|---|---|---|
| ATC Issue -> MEL | 6.164 / 3 / 43 | 6.145 / 4 / 42 | 6.145 / 4 / 41 | 6.145 / 4 / 15 |
| ATC Equipment / Nav Facility / Buildings -> Deviation - Speed | 3.832 / 2 / 37 | 2.682 / 2 / 36 | 2.682 / 2 / 21 | 2.682 / 2 / 5 |
| MEL -> Fatigue | 5.719 / 3 / 43 | 5.719 / 3 / 43 | 5.719 / 3 / 42 | 5.719 / 3 / 6 |
| equipment_problem -> airspace_atc_conflict | 3.115 / 2 / 26 | 1.727 / 2 / 12 | 1.727 / 2 / 11 | 1.727 / 2 / 7 |
| Conflict -> Chart or Publication | 3.156 / 2 / 32 | 3.144 / 2 / 35 | 3.144 / 2 / 17 | 3.144 / 2 / 10 |
| Manuals -> Airport | 2.561 / 2 / 31 | 1.690 / 2 / 29 | 1.690 / 2 / 24 | 1.690 / 2 / 5 |
| Environment - Non Weather Related -> Physiological - Other | 4.025 / 2 / 39 | 4.025 / 2 / 40 | 4.025 / 2 / 32 | 4.025 / 2 / 3 |
| airspace_atc_conflict -> Manuals | 5.445 / 2 / 39 | 5.069 / 3 / 40 | 5.069 / 3 / 35 | 5.069 / 3 / 11 |
| MEL -> Chart or Publication | 4.658 / 2 / 35 | 2.606 / 2 / 34 | 2.606 / 2 / 15 | 2.606 / 2 / 6 |
| Ground Event / Encounter -> Fatigue | 7.450 / 3 / 42 | 6.783 / 3 / 43 | 6.783 / 3 / 42 | 6.783 / 3 / 8 |
| Staffing -> Manuals | 2.783 / 2 / 39 | 2.783 / 2 / 39 | 2.783 / 2 / 26 | 2.783 / 2 / 4 |
| ATC Issue -> Deviation - Speed | 3.573 / 2 / 37 | 3.441 / 2 / 37 | 3.441 / 2 / 21 | 3.441 / 2 / 8 |
| Staffing -> Ground Incursion | 2.312 / 2 / 30 | 2.312 / 2 / 36 | 2.312 / 2 / 28 | 2.312 / 2 / 7 |
| Flight Deck/Cabin/Aircraft Event -> Ground Excursion | 3.694 / 2 / 33 | 3.694 / 2 / 35 | 3.694 / 2 / 25 | 3.694 / 2 / 7 |
| Human Factors -> Manuals | 4.847 / 2 / 39 | 4.847 / 2 / 40 | 4.847 / 2 / 34 | 4.847 / 2 / 4 |
| Incorrect / Not Installed / Unavailable Part -> ATC Issue | 2.879 / 2 / 14 | 0.994 / 2 / 18 | 0.994 / 2 / 15 | 0.994 / 2 / 5 |
| Fatigue -> Other / Unknown | 3.296 / 2 / 42 | 3.296 / 2 / 41 | 3.296 / 2 / 17 | 3.296 / 2 / 4 |
| Staffing -> Other / Unknown | 2.709 / 2 / 40 | 2.709 / 2 / 38 | 2.709 / 2 / 13 | 2.709 / 2 / 5 |
| Deviation / Discrepancy - Procedural -> Staffing | 5.083 / 2 / 40 | 5.083 / 2 / 41 | 5.083 / 2 / 32 | 5.083 / 2 / 6 |
| runway_ground_safety -> Human-Machine Interface | 3.537 / 2 / 35 | 2.640 / 2 / 31 | 2.640 / 2 / 27 | 2.640 / 2 / 15 |
| airspace_atc_conflict -> Troubleshooting | 3.035 / 2 / 34 | 1.995 / 2 / 23 | 1.995 / 2 / 18 | 1.995 / 2 / 9 |
| Ground Incursion -> Fatigue | 7.908 / 4 / 43 | 6.605 / 4 / 43 | 6.605 / 4 / 42 | 6.605 / 4 / 11 |
| ATC Issue -> Other / Unknown | 4.546 / 2 / 40 | 4.210 / 2 / 38 | 4.210 / 2 / 23 | 4.210 / 2 / 7 |
| Software and Automation -> Flight Deck/Cabin/Aircraft Event | 2.489 / 2 / 33 | 2.489 / 2 / 35 | 2.489 / 2 / 35 | 2.489 / 2 / 3 |
| Deviation - Track / Heading -> Staffing | 5.265 / 2 / 37 | 4.679 / 3 / 41 | 4.679 / 3 / 34 | 4.679 / 3 / 18 |
| Physiological - Other -> Airport | 2.780 / 2 / 31 | 2.780 / 2 / 32 | 2.780 / 2 / 28 | 2.780 / 2 / 11 |
| ATC Equipment / Nav Facility / Buildings -> Other / Unknown | 3.509 / 2 / 39 | 3.317 / 2 / 38 | 3.317 / 2 / 22 | 3.317 / 2 / 5 |
| Other / Unknown -> MEL | 4.743 / 3 / 42 | 4.743 / 3 / 42 | 4.743 / 3 / 40 | 4.743 / 3 / 5 |
| Incorrect / Not Installed / Unavailable Part -> Airspace Structure | 2.448 / 2 / 31 | 1.752 / 2 / 26 | 1.752 / 2 / 23 | 1.752 / 2 / 6 |
| Equipment / Tooling -> Flight Deck/Cabin/Aircraft Event | 2.220 / 2 / 13 | 2.217 / 3 / 34 | 2.217 / 3 / 34 | 2.217 / 3 / 4 |
| Ground Excursion -> Airspace Structure | 3.881 / 2 / 34 | 2.354 / 3 / 31 | 2.354 / 3 / 27 | 2.354 / 3 / 8 |
| Situational Awareness -> Ground Excursion | 3.197 / 2 / 38 | 3.197 / 2 / 34 | 3.197 / 2 / 22 | 3.197 / 2 / 3 |
| Deviation - Altitude -> Physiological - Other | 5.032 / 3 / 41 | 4.511 / 3 / 39 | 4.511 / 3 / 34 | 4.511 / 3 / 10 |
| Incorrect / Not Installed / Unavailable Part -> Time Pressure | 1.636 / 2 / 26 | 0.898 / 2 / 16 | 0.898 / 2 / 14 | 0.898 / 2 / 4 |
| Physiological - Other -> Training / Qualification | 2.600 / 2 / 28 | 2.350 / 2 / 27 | 2.350 / 2 / 25 | 2.350 / 2 / 6 |
| ATC Equipment / Nav Facility / Buildings -> Ground Incursion | 2.530 / 2 / 29 | 2.270 / 2 / 35 | 2.270 / 2 / 25 | 2.270 / 2 / 7 |
| Aircraft Equipment -> Airport | 4.715 / 2 / 32 | 2.916 / 2 / 30 | 2.916 / 2 / 26 | 2.916 / 2 / 7 |
| altitude_track_deviation -> Company Policy | 3.290 / 2 / 34 | 2.616 / 2 / 30 | 2.616 / 2 / 29 | 2.616 / 2 / 16 |
| Flight Deck/Cabin/Aircraft Event -> ATC Issue | 3.253 / 2 / 23 | 1.870 / 2 / 21 | 1.870 / 2 / 20 | 1.870 / 2 / 10 |
| Software and Automation -> Ground Excursion | 5.067 / 3 / 42 | 3.146 / 3 / 37 | 3.146 / 3 / 27 | 3.146 / 3 / 12 |
| Other / Unknown -> Deviation - Track / Heading | 2.614 / 2 / 15 | 2.196 / 2 / 32 | 2.196 / 2 / 20 | 2.196 / 2 / 6 |
| Software and Automation -> Human-Machine Interface | 2.375 / 2 / 28 | 1.405 / 2 / 22 | 1.405 / 2 / 15 | 1.405 / 2 / 3 |
| equipment_problem -> Fatigue | 7.046 / 3 / 42 | 7.046 / 3 / 43 | 7.046 / 3 / 39 | 7.046 / 3 / 7 |
| altitude_track_deviation -> ATC Equipment / Nav Facility / Buildings | 4.164 / 2 / 31 | 4.115 / 2 / 37 | 4.115 / 2 / 24 | 4.115 / 2 / 11 |
| Deviation - Speed -> Ground Excursion | 4.149 / 2 / 37 | 2.704 / 2 / 33 | 2.704 / 2 / 20 | 2.704 / 2 / 3 |
| equipment_problem -> ATC Equipment / Nav Facility / Buildings | 5.033 / 2 / 38 | 4.510 / 3 / 38 | 4.510 / 3 / 24 | 4.510 / 3 / 8 |
| Inflight Event / Encounter -> Airspace Violation | 3.928 / 2 / 33 | 3.347 / 2 / 36 | 3.347 / 2 / 29 | 3.347 / 2 / 5 |
| Human Factors -> Chart or Publication | 3.639 / 2 / 35 | 3.268 / 2 / 33 | 3.268 / 2 / 16 | 3.268 / 2 / 6 |
| Ground Incursion -> Manuals | 4.574 / 2 / 39 | 4.449 / 3 / 39 | 4.449 / 3 / 36 | 4.449 / 3 / 12 |
| Environment - Non Weather Related -> Fatigue | 7.182 / 3 / 42 | 6.073 / 3 / 43 | 6.073 / 3 / 42 | 6.073 / 3 / 6 |
