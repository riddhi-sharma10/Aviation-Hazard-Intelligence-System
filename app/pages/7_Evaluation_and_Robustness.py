"""AHIS dashboard, page 7: Evaluation and Robustness. The assistant test, the hand-check, the robustness audit, grounding and the evidence deletion test,
the autoencoder ablation and the bias-by-group link. Every table with its interval and its source."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from ahis.dashboard import charts, evaluation as ev, forecast as fv, reader as rd, theme, ui  # noqa: E402

m = ui.setup("Evaluation and Robustness", "🧪", "How well the assistant did on questions written before it existed, how stable the reader is, and what we could not check.")
tab_a, tab_r, tab_g, tab_b = st.tabs(["Assistant test", "Robustness audit", "Grounding and hallucination", "Bias and the autoencoder"])

with tab_a:
    sc = ui.safe(ev.decision_score, what="the assistant score")
    if sc:
        ans = ev.measure_of_n(ev.ASSISTANT_MD, "answerable questions answered")
        ref = ev.measure_of_n(ev.ASSISTANT_MD, "unanswerable questions refused")
        c = st.columns(3)
        with c[0]:
            ui.card("Decisions correct", f"{sc['correct']} of {sc['total']}", f"{sc['pct']}% (95% interval {sc['lo']}% to {sc['hi']}%)")
        with c[1]:
            ui.card("Answerable questions answered", f"{ans[0]} of {ans[1]}", "one wrongly refused")
        with c[2]:
            ui.card("Unanswerable questions refused", f"{ref[0]} of {ref[1]}", "two wrongly answered")
        st.markdown("50 questions were written **before any assistant code existed**: 20 dev (the rules were tuned on these) and 30 test, frozen by a content hash and **scored once**. "
                    "Nothing was changed after the test results were seen. The gold answers were written by the person who built the evaluation and were not independently reviewed.")
    meas = ui.safe(ev.assistant_measures, what="the test measures")
    if meas is not None:
        ui.table(meas)
    by_type = ui.safe(ev.assistant_by_type, what="the results by question type")
    if by_type is not None:
        ui.table(by_type)
    prec = ui.safe(ev.citation_precision, what="the citation precision")
    if prec:
        st.markdown("#### Citation precision by type")
        ui.plot(charts.citation_bars(prec, m), key="cit")
        ui.table(ev.assistant_citations())
        st.markdown("**Report citations are 100% supported by construction**: under the human-codes-only filter (D-33) every report the assistant retrieves for a label carries it in the analysts' codes, so that figure is not an achievement. "
                    "The graph-edge figure (72% here) is the informative one, because the graph is built from classifier labels.")
        ui.banner(theme.CAVEAT_CITATION)
    ui.source("docs/results/phase5_assistant.md, D-29 to D-34. Intervals are bootstrap intervals over questions (1,000 resamples); 30 questions is small, and one question is 3 points.")

    st.markdown("#### The hand-check of the citation checker (dev run, one reader, 40 claims)")
    hc = ui.safe(ev.handcheck_agreement, what="the hand-check")
    if hc is not None:
        ui.table(hc)
        st.markdown("The checker and the reader agreed on 28 of 40 claims. Of the 12 disagreements, **none was attributed to the checker and all 12 to the analysts' codes** "
                    "(10 missed a label the narrative shows, 2 carried a label it does not). So **\"not supported\" means \"not in the analysts' codes\"**, never \"not in the report\": "
                    "the codes and a reading of the narrative differ on 30% of claims.")
        k = ui.safe(ev.handcheck_by_kind, what="the hand-check by kind")
        if k is not None:
            ui.table(k)
        ui.source("docs/results/phase5_handcheck.md. One reader, 40 claims, dev run only: not independent.")

with tab_r:
    rob = ui.safe(ev.robustness_long, what="the robustness audit")
    if rob is not None and len(rob):
        st.markdown("Edits that should **not** change the labels: synonyms, runway numbers and fix names, typos, and all three. The **flip rate** is the share of reports whose predicted label set changed in any way; the ideal is 0. "
                    "The audit covers the TF-IDF reader only, on 200 dev reports, with seeded rule-based edits: small, and not an adversarial attack.")
        ui.plot(charts.flip_bars(rob, m), key="flip")
        changed = ev.robustness_changed()
        edit = st.selectbox("Edit type", list(ev.PERTURBATIONS), format_func=ev.PERTURBATIONS.get)
        d = rob[rob["edit"] == edit]
        import pandas as pd
        ui.table(pd.DataFrame({"axis": d["axis"], "flip rate [95% CI]": [f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in zip(d["flip"], d["flip_lo"], d["flip_hi"])],
                               "label edits per report": d["edits_per_report"],
                               "change in micro F1 [95% CI]": [f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]" for v, lo, hi in zip(d["dF1"], d["dF1_lo"], d["dF1_hi"])]}))
        if edit in changed:
            st.caption(f"{changed[edit]}% of the 200 narratives were actually changed by this edit.")
        allr = rob[rob["edit"] == "all"].set_index("axis")
        st.markdown(f"Under all three edits together, **{allr.loc['contributing_factor', 'flip']:.0%} of reports change their contributing-factor labels and {allr.loc['human_factor', 'flip']:.0%} change their human-factor labels.** "
                    "Swapping runway numbers and waypoint names is nearly harmless, as it should be; typos and synonyms cause the flips, which fits a bag-of-words model. "
                    "Accuracy against the analysts' codes moves by about 0.01 on three axes; the +0.03 to +0.04 on primary problem is read as noise in a near-tie, not a robustness gain.")
        ui.source("docs/results/phase4_robustness.md, docs/results/phase4_summary.md, D-26")

with tab_g:
    st.markdown("#### Citation checking")
    st.write("Every citation the assistant shows is checked against the analysts' codes (Assistant page, toggle on the left). The results are on the first tab: 54 of 59 citations supported, "
             "and the hand-check shows that the unsupported ones are mostly the codes missing a label the narrative shows.")
    st.markdown("#### The LLM verification pass (dev only)")
    st.write(ui.safe(ev.llm_grounding_note, what="the LLM grounding note", default=""))
    st.markdown("#### Evidence quotes and the deletion test (D-41)")
    st.write("For every label the reader predicts, the sentence that pushes it up the most is returned as a quote, with a support score (the model's probability when it reads only that sentence). "
             "A free stand-in for the LLM verification pass.")
    st.markdown(ui.safe(ev.evidence_deletion_text, what="the deletion test", default=""))
    filt = ui.safe(ev.evidence_filter_table, what="the filtering table")
    if filt is not None:
        st.markdown("**Does filtering labels by the support score improve them?** (eval set, 500 reports, micro F1)")
        ui.table(filt)
        mx = ev.evidence_max_f1_change()
        st.markdown(f"No: filtering changes micro F1 by at most {mx:.3f}, as the LLM verification pass did. The threshold chosen on dev is low, so almost every label passes.")
    ver = ui.safe(ev.evidence_verified_table, what="the verified-labels table")
    if ver is not None:
        st.markdown("**Are verified labels more often right than unverified ones?** (share of predicted labels that are in the analysts' codes)")
        ui.table(ver)
    summary = rd.evidence_summary()
    for v in summary.values():
        st.caption(v)
    ui.banner("It checks that the <b>model's own decision</b> rests on a specific sentence, not that a person would accept the sentence as proof. No person has read the quotes yet "
              "(the hand-check sheet is docs/results/phase4_evidence_examples.md).")
    ui.source("docs/results/phase4_evidence.md, D-41")

with tab_b:
    st.markdown("#### Bias and consistency by group")
    ui.banner(theme.CAVEAT_READER_BIAS)
    gaps = ui.safe(rd.headline_gaps, what="the headline gaps", default=[])
    for g in gaps:
        st.markdown(f"- {g['what']}: micro F1 **{g['group']:.3f}** against **{g['versus']:.3f}** for {g['versus_name']}.")
    ui.link("pages/2_Reports_and_Reader.py", label="Open the full by-group view (Reports and Reader, tab 'Bias by group')")
    st.markdown("#### Autoencoder ablation (no gain)")
    ae = ui.safe(fv.autoencoder_ablation, what="the autoencoder ablation")
    if ae is not None and len(ae):
        d = ae.copy()
        d["name"] = d["comparison"]
        ui.plot(charts.forest(d, "name", m, "Brier difference, with the autoencoder score minus without", facet_col="model", zero_label="no difference"), key="ae_eval")
        ex = fv.excluding_zero(ae)
        st.markdown(f"{len(ae) - len(ex)} of {len(ae)} Brier intervals include 0" + (f"; the one exception is slightly worse, not better ({ex.iloc[0]['model']} {ex.iloc[0]['comparison']}, {ex.iloc[0]['diff']:+.4f})." if len(ex) == 1 else "."))
        ui.source("docs/results/phase4_autoencoder.md, D-26")
ui.footer()
