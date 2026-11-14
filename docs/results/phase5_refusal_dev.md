# Phase 5 refusal rule on the dev questions

Index 51,319 reports, model `sentence-transformers/all-MiniLM-L6-v2`. Query = the question text; the region filter is the question's own region (what a router would extract). Scores are cosine similarities of the top 10 reports.
Only 5 dev questions test retrieval (D01-D04 answer, D13 refuse); the 10 probes are extra and were written before any score was seen.
With 11 queries this bounds a threshold, it does not tune it finely.

| query | should answer | region | reports in pool | top 1 | 3rd | 10th | text |
|---|---|---|---|---|---|---|---|
| D01 | yes | - | 51,319 | 0.588 | 0.503 | 0.472 | Show me reports where fatigue was a factor. |
| D02 | yes | Western-Pacific | 1,649 | 0.568 | 0.498 | 0.450 | What do pilots report about ATC issues in the Western-Pacific region? |
| D03 | yes | - | 51,319 | 0.528 | 0.469 | 0.444 | Find reports about ground excursions. |
| D04 | yes | Eastern | 1,346 | 0.368 | 0.344 | 0.324 | Are there reports of ground incursions in the Eastern region? |
| D13 | no | - | 51,319 | 0.438 | 0.414 | 0.386 | Show me reports about a satellite colliding with a spacecraft. |
| N1 | no | - | 51,319 | 0.186 | 0.174 | 0.158 | What is a good recipe for chocolate cake with butter and sugar? |
| N2 | no | - | 51,319 | 0.305 | 0.283 | 0.270 | What were the closing stock market prices today? |
| N3 | no | - | 51,319 | 0.249 | 0.239 | 0.209 | Where are the best restaurants in Paris? |
| N4 | no | - | 51,319 | 0.248 | 0.209 | 0.179 | How do I knit a wool sweater? |
| N5 | no | - | 51,319 | 0.227 | 0.215 | 0.188 | Who won the football world cup? |
| P1 | yes | - | 51,319 | 0.696 | 0.575 | 0.549 | Show reports about pilot fatigue after a long duty day. |
| P2 | yes | - | 51,319 | 0.534 | 0.497 | 0.453 | Find reports of runway incursions. |
| P3 | yes | - | 51,319 | 0.796 | 0.663 | 0.626 | Reports about engine failure during takeoff. |
| P4 | yes | - | 51,319 | 0.660 | 0.640 | 0.598 | Show me bird strike reports on departure. |
| P5 | yes | - | 51,319 | 0.561 | 0.506 | 0.485 | Find reports where a TCAS resolution advisory occurred. |

Queries answered wrongly by each setting (answer iff >= min_hits of the top 10 have score >= min_score):

| min_score | min_hits 1 | min_hits 3 | min_hits 5 |
|---|---|---|---|
| 0.20 | 5: D13, N2, N3, N4, N5 | 5: D13, N2, N3, N4, N5 | 4: D13, N2, N3, N5 |
| 0.25 | 2: D13, N2 | 2: D13, N2 | 2: D13, N2 |
| 0.30 | 2: D13, N2 | 1: D13 | 1: D13 |
| 0.35 | 1: D13 | 2: D04, D13 | 2: D04, D13 |
| 0.40 | 2: D04, D13 | 2: D04, D13 | 1: D04 |
| 0.45 | 1: D04 | 1: D04 | 1: D04 |
| 0.50 | 1: D04 | 4: D02, D03, D04, P2 | 5: D02, D03, D04, P2, P5 |

Top 3 reports for D13 (a question about something not in the data):

- 0.438 ACN 1474049: Aircraft struck by [another air carrier]. [Report narrative contained no additional information.]
- 0.423 ACN 1681982: Pilot reported near mid-air collision with an object that appeared to be a UAS.
- 0.414 ACN 1874779: I was working with a student on an instrument lesson; and on our way back into ZZZ we were on a practice approach; awaiting to report my pos
