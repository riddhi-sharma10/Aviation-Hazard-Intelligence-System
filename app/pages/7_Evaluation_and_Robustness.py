"""AHIS dashboard: Evaluation and Robustness. How well the assistant did, how stable the reader is, and what the autoencoder added."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from ahis.dashboard import charts, eval_view as ev, mdtables, ui  # noqa: E402

m = ui.setup("Evaluation and Robustness", "🧪", "The checks behind the claims: the assistant's test, the reader's stability and the autoencoder ablation.")

tab_a, tab_r, tab_ae = st.tabs(["Assistant", "Reader robustness", "Autoencoder feature"])

with tab_a:
    d = ev.decision_score()
    prec = ev.citation_precision()
    c = st.columns(4)
    with c[0]:
        ui.card("Right decision", f"{d['correct']} of {d['total']}", f"{d['pct']}% [{d['lo']}%, {d['hi']}%]")
    with c[1]:
        ui.card("Report citations", f"{prec['reports'][0]} of {prec['reports'][1]} supported", "100% by construction")
    with c[2]:
        ui.card("Graph-edge citations", f"{prec['graph edges'][0]} of {prec['graph edges'][1]} supported", "the informative figure")
    with c[3]:
        ui.card("Forecast rows", f"{prec['forecast rows'][0]} of {prec['forecast rows'][1]} supported", "match the pinned file")
    st.markdown("The 30 test questions were written **before any assistant code existed**, frozen by a content hash and **scored once** after every rule was frozen. "
                "Nothing was changed after seeing the test results.")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Citations shown, by what the analysts' codes say**")
        ui.plot(charts.citation_bars(prec, m), key="cites")
    with right:
        st.markdown("**How to read this**")
        st.markdown("- Report citations pass **by construction**: the label filter uses the same analysts' codes, so this is not an achievement.\n"
                    "- The graph-edge figure is the informative one, because the graph is built from classifier labels.\n"
                    "- 'Not supported' means *not in the analysts' codes*. In the dev hand-check the codes and a reading of the narrative differed on 30% of claims.")
    st.markdown("**By question type**")
    ui.table(ev.assistant_by_type())
    st.markdown("**Failures, listed plainly (none was patched)**")
    ui.table(ev.assistant_failures())
    with st.expander("Dev versus test"):
        ui.table(ev.assistant_dev_vs_test())
        st.caption("The dev numbers describe tuning. The test is lower, as expected.")
    ui.banner("Only 19 of the 30 questions produce citations and 5 produce graph citations, so every interval is wide. Gold answers were written by the person who built the evaluation.", "info")
    st.caption("Source: docs/results/phase5_assistant.md.")

with tab_r:
    rob = ev.robustness_tables()
    st.markdown("The reader is tested on **200 dev reports** after edits that should not change the labels: plain synonyms (reword), runway numbers and fix names "
                "(entities), spelling slips (typos) and all three together. The **ideal flip rate is 0**. This is a small hand-written test, not an adversarial attack.")
    ui.plot(charts.flip_bars(rob, m), key="flip")
    worst = rob.sort_values("flip", ascending=False).iloc[0]
    st.markdown(f"The largest instability is **{worst['axis'].replace('_', ' ')}** under **{worst['edit']}**: {worst['flip']:.1%} of reports changed their label set "
                f"(95% interval {worst['flip_lo']:.1%} to {worst['flip_hi']:.1%}). Mean flip rate by edit: "
                + ", ".join(f"{k} {v:.1%}" for k, v in rob.groupby("edit", sort=False)["flip"].mean().items()) + ".")
    with st.expander("Full table, including the change in F1 against the analysts' codes"):
        ui.table(rob.round(3))
    with st.expander("Summary from the write-up"):
        st.markdown(mdtables.section(mdtables.read_text("docs/results/phase4_summary.md"), "Robustness audit"))
    st.caption("Source: docs/results/phase4_robustness.md.")

with tab_ae:
    st.markdown("An autoencoder's reconstruction error on weather and traffic was added as an extra feature to each model (the `_ae` groups), "
                "with the same rows, folds and hyperparameters, so the models differ in that one column only.")
    paired_all = ev.autoencoder_paired()
    brier = paired_all[paired_all["metric"] == "brier"]
    n_zero = int(((brier["lo"] <= 0) & (brier["hi"] >= 0)).sum())
    paired = brier[brier["comparison"].isin(["A_ae vs A", "A+_ae vs A+", "B_ae vs B"])].copy()
    paired["label"] = paired["model"].map({"logreg": "Logistic regression", "hgb": "Gradient boosting"}) + " · " + paired["comparison"]
    ui.plot(charts.forest(paired, "label", m, title="Brier difference with the anomaly score, first minus second (negative favours the score)"), key="ae")
    if n_zero == len(brier):
        st.success(f"The score changed nothing detectable: all {len(brier)} Brier intervals include 0.")
    else:
        odd = brier[~((brier["lo"] <= 0) & (brier["hi"] >= 0))]
        st.success(f"The score changed nothing detectable: {n_zero} of {len(brier)} Brier intervals include 0. The exception"
                   f"{'s' if len(odd) > 1 else ''}: " + "; ".join(f"{r['model']} {r['comparison']} ({r['diff']:+.4f}, {r['reading']})" for _, r in odd.iterrows())
                   + ". With 12 ablation tests, one such interval is not a finding.")
    with st.expander("Pooled results with the autoencoder groups"):
        p = ev.autoencoder_pooled()
        ui.table(p[["model", "group", "n", "positives", "base_rate", "pr_auc", "roc_auc", "brier"]])
    with st.expander("Summary from the write-up"):
        st.markdown(mdtables.section(mdtables.read_text("docs/results/phase4_summary.md"), "Autoencoder anomaly score"))
    st.caption("Source: docs/results/phase4_autoencoder.md. Gradient-boosting rows are not reproducible across machines (D-26); quote the pinned files.")
