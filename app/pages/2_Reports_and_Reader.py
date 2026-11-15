"""AHIS dashboard: Reports and Reader. One real report with the reader's labels next to the analysts' codes, and how good the reader is."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from ahis.dashboard import charts, mdtables, reader_view as rv, theme, ui  # noqa: E402

m = ui.setup("Reports and Reader", "📄", "A real report, the labels our free reader gives it, and the analysts' own codes beside them.")

tab_read, tab_f1 = st.tabs(["Read a report", "How good is the reader?"])

# ---- read a report ------------------------------------------------------------------------------------------------------------
with tab_read:
    ui.guard(["data/interim/asrs_clean.csv", "data/processed/labels/labels_long.csv"])
    labels = ui.load_labels()
    corpus = ui.load_corpus()
    ui.banner("The reader is a TF-IDF classifier. Its labels here are <b>out-of-fold</b>: it never saw this report in training. "
              "The analysts' codes are noisy too (a hand-check found them differing from a reading of the narrative on 30% of claims), "
              "so the two are compared and neither is called the truth.", "info")
    split = st.radio("Pick from", ["test", "val", "train", "any"], horizontal=True, format_func=lambda s: {"test": "Test reports", "val": "Validation reports",
                     "train": "Training reports", "any": "All reports"}[s])
    options = rv.sample_acns(labels, corpus, None if split == "any" else split, n=15)
    c1, c2 = st.columns([2, 2])
    picked = c1.selectbox("A real report (ACN)", options, help="A reproducible sample. Type an ACN on the right to open any report.")
    typed = c2.text_input("...or type an ACN", "")
    acn = typed.strip() or picked
    if acn.startswith("9"):
        st.error("ACNs starting with 9 are synthetic test data and are never shown.")
        st.stop()
    if acn not in corpus:
        st.warning(f"ACN {acn} is not in the corpus.")
        st.stop()
    meta = labels[labels["acn"] == acn].iloc[0] if (labels["acn"] == acn).any() else None
    head = f"ACN {acn} · {corpus.month(acn)}" + (f" · {meta['region']} region · {meta['split']} split" if meta is not None else "")
    st.markdown(f"#### {head}")
    st.markdown(f'<div class="ahis-card" style="line-height:1.55">{corpus.narrative(acn)}</div>', unsafe_allow_html=True)
    st.caption("Only the narrative goes to the reader. The ASRS synopsis (which leaks the codes) and the ACN are never used.")

    cmp = rv.compare_labels(labels, corpus, acn)
    agree = rv.agreement(cmp)
    for axis in rv.AXES:
        c = cmp[axis]
        a = agree[axis]
        st.markdown(f"**{rv.AXIS_NAMES[axis]}**" + (f" · overlap {a:.0%}" if a is not None else " · no labels on either side"))
        k1, k2, k3 = st.columns(3)
        k1.markdown("Both agree<br>" + ui.chips(c["agree"]), unsafe_allow_html=True)
        k2.markdown("Reader only<br>" + ui.chips(c["reader_only"]), unsafe_allow_html=True)
        k3.markdown("Analysts only<br>" + ui.chips(c["analysts_only"]), unsafe_allow_html=True)
    with st.expander("The reader's probability for every label"):
        axis = st.selectbox("Axis", rv.AXES, format_func=rv.AXIS_NAMES.get)
        ui.table(rv.reader_probabilities(labels, acn, axis).round(3))
        st.caption("A label is predicted when its probability passes the reader's threshold (set on the validation split).")

# ---- how good is the reader ---------------------------------------------------------------------------------------------------
with tab_f1:
    f1 = rv.f1_long()
    st.markdown("Scores are against the analysts' ASRS codes on the 500-report **eval set**, which was locked before any tuning. "
                "Because the codes are noisy, **F1 has a ceiling below 1.0**. The human ceiling estimate was planned and is still open (docs/FUTURE_WORK.md).")
    axis = st.radio("Label axis", sorted(f1["axis"].unique()), horizontal=True, format_func=lambda a: a.replace("_", " "))
    metric = st.radio("Metric", ["micro_f1", "macro_f1"], horizontal=True, format_func={"micro_f1": "Micro F1", "macro_f1": "Macro F1"}.get)
    ui.plot(charts.f1_bars(f1, axis, metric, m), key="f1")
    st.caption("Bars show F1 with a 95% bootstrap interval over reports. Source: docs/results/phase1_f1_table.md.")
    best = f1[(f1["axis"] == axis)].sort_values(metric, ascending=False).iloc[0]
    st.markdown(f"On **{axis.replace('_', ' ')}**, the highest {metric.replace('_', ' ')} is **{best['system_name']}** at {best[metric]:.3f}. "
                "Differences between readers on some axes are within their intervals, so do not read the order too strongly.")
    with st.expander("Table, all axes"):
        ui.table(f1[["axis", "system_name", "micro_P", "micro_R", "micro_f1", "micro_lo", "micro_hi", "macro_f1", "macro_lo", "macro_hi"]])
    with st.expander("The LLM experiment and why no LLM is used for bulk labelling"):
        st.markdown(mdtables.read_text("docs/results/phase1_llm_writeup.md"))
    st.caption("TF-IDF is the best free reader for Phases 2 to 5 (D-16). A fair DistilBERT re-run is still pending (D-27), so we do not claim a Transformer cannot beat it.")
