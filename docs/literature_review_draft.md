# Literature review (draft, from the Project doc and the v2 review)

Status: DRAFT. Every entry needs a second read before it goes into the report. Entries marked UNVERIFIED were not read in full.
Wording rule: "we found no...", never "nobody has...".

## 1. LLMs extracting information from aviation safety reports (Reader)
- Tanguy, Tulechki et al. - NLP for aviation safety reports, classification to interactive analysis. Pre-LLM framing of the task.
- Survey: "Applications of natural language processing in aviation safety" (arXiv 2501.06210).
- "Examining the Potential of Generative Language Models for Aviation Safety Analysis... Using ASRS" (Aerospace, 2023).
  GPT-3.5 for synopses and human-factors identification, compared with analyst labels (about 0.61 precision on human factors).
  Retrospective; no forecasting, no fusion with weather or traffic.
- "Information Extraction of Aviation Accident Causation Knowledge Graph: An LLM-Based Approach" (Electronics, 2024, AACKG).
  Few-shot Claude 3.5 with a self-judgment verification step over 5,364 ASN reports. Closest match to our extraction + graph
  + verification. Cite directly; our verification pass is not new in kind.
- UMD work on LLM summarization of ASRS incidents.
- "Retrieval-Augmented Generation-aided causal identification of aviation accidents: A large language model
  methodology" (Ren, Zhang, Jia, Zhang - Expert Systems with Applications / ScienceDirect, also on SSRN).
  VERIFIED 2026-10-19 via the SSRN abstract page (papers.ssrn.com/sol3/papers.cfm?abstract_id=5017022;
  ScienceDirect stayed paywalled). The paper's own method is named **RACI** (Retrieval-Augmented Causal
  Identification): SBERT retriever + adversarial training + Qwen2-7b generator, with a noise-filtering
  mechanism; mAP 0.815, mNDCG 0.761 on "real-world reports" (source/count not given in the abstract).
  Confirmed: retrospective cause identification only - no forecasting, no structured weather/traffic fusion,
  text-only. Does not narrow our novelty claim (fusion + forecasting remains unaddressed by this paper).

## 2. Closest prior art to check before any novelty sentence
- Zhang & Mahadevan (2019) - fuses text and structured data at the event level. Our target is airport-month forecasting;
  state the difference precisely after re-reading.
- arXiv 2608.04697 (HaGen) - traceable LLM hazard scenarios from ASRS. VERIFIED 2026-10-13 (full abstract read):
  given a target adverse outcome, generates candidate hazard scenarios (a structured factor hypothesis plus a
  narrative), scores plausibility by historical co-occurrence, and traces each scenario to the most similar
  held-out ASRS reports. A hybrid variant conditions the narrative on a structured hypothesis from evolutionary
  abduction. Compares LLMs, zero-shot/few-shot, optional fine-tuning. Confirmed: no predictive forecasting, no
  fusion with weather/traffic data - it generates and traces scenarios from report text only. Mentions weather/ATC
  as factors that shape hazards but does not use structured weather data as model input. Safe to cite as "closest
  on scenario generation, does not forecast."
- AI4AirSafe and arXiv 2604.13101 ("Building Trust in the Skies") - aviation knowledge graphs with LLMs.
- arXiv 2608.18017 - prior-guided LLM explanation of flight safety events (structured flight parameters, single events, explanation not forecasting).
- D-7 closed 2026-10-19: RACI = the Ren/Zhang/Jia paper above, not a separate item (see section 1). The
  other three items were not real literature-review entries - see docs/decisions.md D-7.

## 3. Knowledge graphs for aviation causal analysis
- ScienceDirect 2026: BERTopic + GPT-4o KG on ATSB reports; descriptive, states it is not predictive.
- Applied Sciences 2024: causation correlation via KG.
- Georgia Tech: expanding an aviation KG with deep learning.
- Across those we read, none ran a classical search (A*, Dijkstra) over the graph to rank explanation paths. That is "we found no",
  not "does not exist".

## 4. Delay and risk forecasting with data fusion (Predictor)
- PLOS ONE 2026 delay benchmark; ScienceDirect 2024 multi-source delay prediction (all structured); MDPI 2026 delay propagation in extreme weather;
  CNN fusion of meteorological data; LLM4Delay (trajectory modality).
- In what we read, fused sources were structured or trajectory data, not signal extracted from report text. Our A+ control
  is what makes a claim about text signal defensible, because raw report counts already carry much of that information.

## 5. Hallucination and RAG faithfulness (Assistant)
- Hallucination surveys (arXiv 2510.06265; ACM TOIS), RAG hallucination-mitigation review (Mathematics 2025), a RAG faithfulness benchmark (Machine Learning 2026).
  We apply established patterns; we do not claim a new method.

## 6. Autoencoders for aviation anomalies
- Terminal airspace trajectories, flight data VAE (Aerospace 2020), autoencoding features for aviation ML (arXiv 2011.01464), operations anomaly framework.
  Established on trajectory and sensor data; our use on airport-level weather and traffic is an extension, not a new technique.

## 7. Robustness and paraphrase sensitivity
- WASSA 2026 paraphrase sensitivity; paraphrase-induced output-mode collapse (arXiv 2605.04665); robustness of benchmark-based LLM evaluation (arXiv 2509.04013).

## 8. Practice context
- FAA ASIAS; DOT OIG report noting FAA still struggles to predict, not just track, safety risk; FAA RFI on AI integration of safety data with predictive tools.

## Gap summary (as graded so far)
| Claim | Status |
|---|---|
| LLM extraction of factors from ASRS text | Established - build on it |
| Aviation causal knowledge graphs | Established |
| Search over an aviation causal graph to rank explanation paths | We found no prior use in what we read |
| Text-derived signal improves forecasting beyond raw report counts (B vs A+) | We found no test of this; needs the closest-paper re-reads |
| Gold-label validation | Partly addressed elsewhere; ours is broader multi-label |
| Robustness audit in aviation extraction | We found none in the papers read |

## Update log
- 2026-10-13: Verified HaGen (arXiv 2608.04697) by direct read - confirms it is scenario generation, not a
  predictor. The Ren/Zhang/Jia RAG-causal-identification paper remains unread (SSRN/ScienceDirect blocked
  automated access twice); someone on the team needs to open it manually before the related-work section is
  finalized.
- 2026-10-19: Verified the Ren/Zhang/Jia paper via its SSRN abstract page (full PDF still paywalled, but the
  abstract was enough to confirm no forecasting/fusion). D-7 prior-art backlog closed - see docs/decisions.md
  D-7 for a correction: three other "unread" items ("96.2%", SafeAeroBERT, "ASO link") in an earlier version of
  this log were not real items in this project's literature review and have been dropped.
