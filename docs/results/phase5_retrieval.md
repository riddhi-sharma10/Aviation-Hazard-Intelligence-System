# Phase 5 retrieval check

Index: 51,319 reports, model `sentence-transformers/all-MiniLM-L6-v2`, exact cosine search. Query = the label's own name; a hit is right when the label
is in the report's **human** ASRS codes. Precision is over the top 10 reports. Prevalence is the label's share of all reports,
which is what random retrieval would score. Intervals are bootstrap intervals over the retrieved reports, so they are wide.
Label names are crude queries (a label like "Human Factors" says nothing); this checks the search, not the assistant.

**Macro over 44 labels:** precision@10 0.502 [0.414, 0.595] against a mean prevalence of 0.136; 38 of 44 labels score above their own prevalence.

| axis | label | reports with label | prevalence | precision@10 [95% CI] | lift |
|---|---|---|---|---|---|
| contributing_factor | MEL | 584 | 0.011 | 0.70 [0.40, 0.90] | 61.5x |
| contributing_factor | Incorrect / Not Installed / Unavailable Part | 280 | 0.005 | 0.30 [0.10, 0.60] | 55.0x |
| human_factor | Fatigue | 947 | 0.018 | 0.90 [0.70, 1.00] | 48.8x |
| contributing_factor | Staffing | 644 | 0.013 | 0.60 [0.30, 0.90] | 47.8x |
| contributing_factor | Equipment / Tooling | 733 | 0.014 | 0.60 [0.30, 0.90] | 42.0x |
| contributing_factor | Logbook Entry | 168 | 0.003 | 0.10 [0.00, 0.30] | 30.5x |
| human_factor | Physiological - Other | 1,162 | 0.023 | 0.60 [0.30, 0.90] | 26.5x |
| anomaly | Airspace Violation | 2,013 | 0.039 | 0.90 [0.70, 1.00] | 22.9x |
| anomaly | Deviation - Speed | 1,701 | 0.033 | 0.60 [0.30, 0.90] | 18.1x |
| contributing_factor | Chart or Publication | 2,565 | 0.050 | 0.90 [0.70, 1.00] | 18.0x |
| anomaly | Deviation - Track / Heading | 3,329 | 0.065 | 1.00 [1.00, 1.00] | 15.4x |
| contributing_factor | ATC Equipment / Nav Facility / Buildings | 1,560 | 0.030 | 0.40 [0.10, 0.70] | 13.2x |
| contributing_factor | Weather | 4,808 | 0.094 | 1.00 [1.00, 1.00] | 10.7x |
| contributing_factor | Software and Automation | 1,581 | 0.031 | 0.30 [0.10, 0.60] | 9.7x |
| human_factor | Training / Qualification | 4,946 | 0.096 | 0.90 [0.70, 1.00] | 9.3x |
| anomaly | Flight Deck/Cabin/Aircraft Event | 5,034 | 0.098 | 0.90 [0.70, 1.00] | 9.2x |
| anomaly | Deviation - Altitude | 4,448 | 0.087 | 0.70 [0.40, 1.00] | 8.1x |
| anomaly | Ground Incursion | 2,155 | 0.042 | 0.30 [0.10, 0.60] | 7.1x |
| contributing_factor | Company Policy | 3,715 | 0.072 | 0.50 [0.20, 0.80] | 6.9x |
| contributing_factor | Airspace Structure | 4,309 | 0.084 | 0.50 [0.20, 0.80] | 6.0x |
| anomaly | Ground Excursion | 1,725 | 0.034 | 0.20 [0.00, 0.50] | 6.0x |
| contributing_factor | Manuals | 915 | 0.018 | 0.10 [0.00, 0.30] | 5.6x |
| human_factor | Workload | 8,791 | 0.171 | 0.90 [0.70, 1.00] | 5.3x |
| anomaly | Conflict | 10,623 | 0.207 | 1.00 [1.00, 1.00] | 4.8x |
| human_factor | Distraction | 7,573 | 0.148 | 0.70 [0.40, 1.00] | 4.7x |
| anomaly | Ground Event / Encounter | 7,557 | 0.147 | 0.50 [0.20, 0.80] | 3.4x |
| human_factor | Other / Unknown | 1,519 | 0.030 | 0.10 [0.00, 0.30] | 3.4x |
| contributing_factor | Airport | 3,866 | 0.075 | 0.20 [0.00, 0.50] | 2.7x |
| human_factor | Communication Breakdown | 15,756 | 0.307 | 0.80 [0.50, 1.00] | 2.6x |
| anomaly | ATC Issue | 8,851 | 0.172 | 0.40 [0.10, 0.70] | 2.3x |
| human_factor | Situational Awareness | 22,312 | 0.435 | 0.80 [0.50, 1.00] | 1.8x |
| human_factor | Confusion | 8,451 | 0.165 | 0.30 [0.10, 0.60] | 1.8x |
| contributing_factor | Procedure | 16,316 | 0.318 | 0.50 [0.20, 0.80] | 1.6x |
| human_factor | Human-Machine Interface | 3,742 | 0.073 | 0.10 [0.00, 0.30] | 1.4x |
| human_factor | Time Pressure | 7,493 | 0.146 | 0.20 [0.00, 0.50] | 1.4x |
| contributing_factor | Human Factors | 30,731 | 0.599 | 0.80 [0.50, 1.00] | 1.3x |
| anomaly | Deviation / Discrepancy - Procedural | 33,143 | 0.646 | 0.80 [0.50, 1.00] | 1.2x |
| human_factor | Troubleshooting | 8,748 | 0.170 | 0.20 [0.00, 0.50] | 1.2x |
| anomaly | Aircraft Equipment | 21,045 | 0.410 | 0.40 [0.10, 0.70] | 1.0x |
| contributing_factor | Environment - Non Weather Related | 6,776 | 0.132 | 0.10 [0.00, 0.30] | 0.8x |
| contributing_factor | Aircraft | 21,355 | 0.416 | 0.20 [0.00, 0.50] | 0.5x |
| anomaly | Inflight Event / Encounter | 12,853 | 0.250 | 0.10 [0.00, 0.30] | 0.4x |
| anomaly | Other | 8 | 0.000 | 0.00 [0.00, 0.00] | 0.0x |
| anomaly | No Specific Anomaly Occurred | 632 | 0.012 | 0.00 [0.00, 0.00] | 0.0x |
