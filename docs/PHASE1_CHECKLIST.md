# Phase 1 checklist - Reader (extraction vs ASRS gold labels)

Goal: a measured F1 table comparing readers (keyword rules, TF-IDF, fine-tuned Transformer, LLM
prompt styles) against ASRS analyst codes. Rule since D-15: **no more LLM usage or API credits**;
the LLM part is the finished dev-set experiment below.

## A. Lock the experiment (D-10, D-11) - done
- [x] Train / val / test splits fixed (train <= 2022-12, val 2023, test 2024-01..2026-05)
- [x] 200-report dev set (2023) and 500-report eval set (2024-2026) committed in `configs/eval_sets/`
- [x] LLM input = narrative only (no synopsis, no ACN); enforced and tested

## B. Scoring harness - done
- [x] Per-axis micro / macro / per-class F1, bootstrap CIs over reports, paired bootstrap tests
- [x] One prediction format for every system (`reader/scoring.py`, `scripts/score_reader.py`)

## C. Baselines - done (D-13)
- [x] Prevalence, keyword rules, TF-IDF + logistic regression; scored on dev and eval
      (`docs/results/phase1_f1_table.md`, `docs/results/phase1_dev_f1_table.md`)

## D. LLM experiment - done, closed (D-14, D-15)
- [x] zero-shot / few-shot / structured prompts + verification, `claude-sonnet-4-6`, 200 dev reports
- [x] Result: TF-IDF beats every LLM style; the LLM is precise but under-labels (5.7 vs 7.7 labels
      per report), missing ASRS coding conventions; verification changes F1 by <= 0.01
- [-] Eval-set LLM runs and the 8,864-report production run: cancelled (D-15, no more usage)

## E. Fine-tuned Transformer baseline (free, runs locally) - to do
- [x] Fine-tuned DistilBERT on the full train split on free Colab (T4), thresholds tuned on a 2,000-report val subset (`notebooks/train_distilbert_colab.ipynb`)
- [x] Fair re-run (`distilbert_512`: full train, 512 tokens, 4 epochs, best epoch on val): no clear gain, TF-IDF stays (D-38)
- [x] Scored on dev and eval with the same harness; added to both tables
- [x] Best free reader for Phase 2-3: **TF-IDF + logistic regression** (D-16). Paired bootstrap on eval: TF-IDF better on anomaly (-0.038, p<0.001) and human_factor (-0.032, p=0.008); contributing_factor and primary_problem are ties (p=0.42, 0.09)

## F. Analysis and write-up - to do
- [x] Final tables: eval set (all non-LLM readers) + dev set (all readers incl. LLM) in `docs/results/`
- [x] Error analysis: `docs/results/phase1_error_analysis.md` (dev set; 50-report sample + counts)
- [-] Ceiling estimate (optional, needs two humans; Claude cannot stand in, D-15): sheet + scorer are ready, `python3 scripts/ceiling.py make|score`, files in `docs/ceiling/`. Two teammates label 50 dev reports (~20 min each) -> run score. Not blocking Phase 2
- [x] LLM experiment write-up: `docs/results/phase1_llm_writeup.md`
